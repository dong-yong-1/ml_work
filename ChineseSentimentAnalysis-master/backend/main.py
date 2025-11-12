#!/usr/bin/env python3
# coding: utf-8

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Literal, Optional, Dict, Any
import uuid
import time
import os
import json
import asyncio

from services.trainer import JobManager, DLTrainParams, MLTrainParams
from services.infer import predict_dl, predict_ml
from services.model_registry import load_registry, remove_entry, update_entry

app = FastAPI(title="Sentiment Analysis Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
    allow_credentials=True,
)

# 暴露输出目录静态访问（前端可直接取曲线/模型）
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))
app.mount("/files", StaticFiles(directory=DATA_DIR), name="files")

job_manager = JobManager()


class TrainRequest(BaseModel):
    framework: Literal["dl", "ml"] = "dl"
    algorithm: str = "bilstm"
    seed: int = 42
    # DL
    epochs: int = 3
    batch_size: int = 64
    max_len: int = 70
    lr: float = 2e-3
    min_freq: int = 2
    max_size: int = 50000
    # ML
    ngram_max: int = 1
    min_df: int = 2
    max_features: int = 80000
    grid: bool = False
    # Data
    train_path: str = "../data/input/training_set.txt"
    val_path: str = "../data/input/validation_set.txt"


class PredictRequest(BaseModel):
    framework: Literal["dl", "ml"] = "dl"
    model_id: Optional[str] = None
    text: str
    arch: Literal["mlp", "cnn", "lstm", "bilstm"] = "bilstm"  # dl only
    model_path: Optional[str] = None  # 可直接指定文件


@app.get("/api/health")
def health():
    return {"status": "ok", "time": int(time.time())}


@app.post("/api/train")
def start_train(req: TrainRequest, bg: BackgroundTasks):
    job_id = str(uuid.uuid4())
    if req.framework == "dl":
        params = DLTrainParams(
            algorithm=req.algorithm,
            seed=req.seed,
            epochs=req.epochs,
            batch_size=req.batch_size,
            max_len=req.max_len,
            lr=req.lr,
            min_freq=req.min_freq,
            max_size=req.max_size,
            train_path=req.train_path,
            val_path=req.val_path,
        )
        bg.add_task(job_manager.run_dl_job, job_id, params)
    else:
        params = MLTrainParams(
            algorithm=req.algorithm,
            min_df=req.min_df,
            max_features=req.max_features,
            ngram_max=req.ngram_max,
            grid=req.grid,
            train_path=req.train_path,
            val_path=req.val_path,
        )
        bg.add_task(job_manager.run_ml_job, job_id, params)
    return {"job_id": job_id}


@app.get("/api/train/{job_id}/status")
def job_status(job_id: str):
    status = job_manager.get_status(job_id)
    if status is None:
        raise HTTPException(404, "job not found")
    return status


@app.get("/api/train/{job_id}/result")
def job_result(job_id: str):
    result = job_manager.get_result(job_id)
    if result is None:
        raise HTTPException(404, "job not found or not finished")
    return result


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.framework == "dl":
        pred, probs = predict_dl(
            text=req.text,
            model_path=req.model_path or "../data/output_pt/best_model_bilstm.pt",
            arch=req.arch,
        )
        return {"pred": pred, "probs": probs}
    else:
        pred = predict_ml(
            text=req.text,
            model_path=req.model_path or "../data/output_pt/ml_svm.joblib",
            vectorizer_path="../data/output_pt/tfidf_vectorizer.joblib",
        )
        return {"pred": pred}


@app.get("/api/models")
def list_models():
    items = load_registry(DATA_DIR)
    # 格式化时间戳为可读格式
    for item in items:
        if "created_at" in item:
            ts = item["created_at"]
            if isinstance(ts, (int, float)):
                from datetime import datetime
                item["created_at"] = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    return {"models": items}


@app.get("/api/metrics/{model_id}")
def get_metrics(model_id: str):
    # 查找 registry，返回历史或混淆矩阵路径
    items = load_registry(DATA_DIR)
    for it in items:
        if it.get("model_id") == model_id:
            # 对于 DL，尝试读取 history_json 返回内容；ML 返回 cm_png 路径
            arts = it.get("artifacts", {})
            if it.get("framework") == "dl":
                hist_rel = arts.get("history_json")
                if not hist_rel:
                    return {"framework": "dl", "model_id": model_id, "best_val_acc": it.get("best_val_acc", 0.0), "history": None, "artifacts": arts}
                # 从 /files/output_pt/xxx.json 提取文件名
                hist_filename = os.path.basename(hist_rel.replace("/files/output_pt/", ""))
                hist_path = os.path.join(DATA_DIR, "output_pt", hist_filename)
                try:
                    with open(hist_path, "r", encoding="utf-8") as f:
                        import json
                        history = json.load(f)
                    return {
                        "framework": "dl",
                        "model_id": model_id,
                        "best_val_acc": it.get("best_val_acc", 0.0),
                        "history": history,
                        "artifacts": arts
                    }
                except Exception as e:
                    return {
                        "framework": "dl",
                        "model_id": model_id,
                        "best_val_acc": it.get("best_val_acc", 0.0),
                        "history": None,
                        "artifacts": arts,
                        "error": str(e)
                    }
            else:
                # ML模型：尝试加载混淆矩阵和分类报告
                cm_data = None
                report = None
                # 尝试从保存的JSON文件加载
                cm_json_path = os.path.join(DATA_DIR, "output_pt", f"{model_id}_cm.json")
                report_json_path = os.path.join(DATA_DIR, "output_pt", f"{model_id}_report.json")
                try:
                    if os.path.exists(cm_json_path):
                        with open(cm_json_path, "r", encoding="utf-8") as f:
                            import json
                            cm_data = json.load(f)
                            import logging
                            logging.info(f"Loaded confusion matrix from {cm_json_path}: {cm_data}")
                    else:
                        # 如果文件不存在，记录日志
                        import logging
                        logging.warning(f"Confusion matrix file not found: {cm_json_path}")
                        # 尝试列出目录中的文件
                        output_dir = os.path.join(DATA_DIR, "output_pt")
                        if os.path.exists(output_dir):
                            files = os.listdir(output_dir)
                            cm_files = [f for f in files if f.endswith("_cm.json")]
                            logging.info(f"Available cm.json files: {cm_files}")
                    if os.path.exists(report_json_path):
                        with open(report_json_path, "r", encoding="utf-8") as f:
                            import json
                            report = json.load(f)
                        # 从分类报告中提取准确率（如果注册表中没有）
                        if it.get("best_val_acc", 0.0) == 0.0 and report:
                            best_val_acc = report.get("accuracy", 0.0)
                            # 更新注册表中的准确率
                            if best_val_acc > 0:
                                update_entry(DATA_DIR, model_id, {"best_val_acc": best_val_acc})
                    else:
                        # 如果文件不存在，记录日志
                        import logging
                        logging.warning(f"Classification report file not found: {report_json_path}")
                except Exception as e:
                    import logging
                    logging.error(f"Failed to load ML metrics: {e}")
                    pass
                return {
                    "framework": "ml",
                    "model_id": model_id,
                    "best_val_acc": it.get("best_val_acc", 0.0) if it.get("best_val_acc", 0.0) > 0 else (report.get("accuracy", 0.0) if report else 0.0),
                    "artifacts": arts,
                    "confusion_matrix": cm_data,
                    "classification_report": report
                }
    raise HTTPException(404, "model not found")


@app.get("/api/train/{job_id}/stream")
async def stream_training_progress(job_id: str):
    """SSE流式推送训练进度"""
    async def event_generator():
        job_manager = JobManager()
        last_progress = None
        while True:
            status = job_manager.get_status(job_id)
            if not status:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break
            
            current_status = status.get("status", "")
            if current_status in ["finished", "failed"]:
                # 训练完成或失败，发送最终状态
                yield f"data: {json.dumps({'status': current_status, 'message': status.get('message', ''), 'final': True})}\n\n"
                break
            
            # 检查是否有新的进度更新
            progress = status.get("progress")
            if progress and progress != last_progress:
                last_progress = progress
                yield f"data: {json.dumps({'status': 'running', 'progress': progress, 'message': status.get('message', '')})}\n\n"
            
            await asyncio.sleep(0.5)  # 每0.5秒推送一次
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    """删除模型（从注册表中移除，并删除相关文件）"""
    import shutil
    import logging
    logger = logging.getLogger(__name__)
    
    items = load_registry(DATA_DIR)
    model_info = None
    for it in items:
        if it.get("model_id") == model_id:
            model_info = it
            break
    if not model_info:
        raise HTTPException(404, f"Model {model_id} not found")
    
    # 删除文件
    artifacts = model_info.get("artifacts", {})
    deleted_files = []
    failed_files = []
    
    # 删除 artifacts 中的文件
    for key, rel_path in artifacts.items():
        if rel_path and rel_path.startswith("/files/"):
            # 转换路径：/files/output_pt/xxx.pt -> data/output_pt/xxx.pt
            rel_file_path = rel_path.replace("/files/", "").lstrip("/")
            file_path = os.path.join(DATA_DIR, rel_file_path)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    deleted_files.append(file_path)
                    logger.info(f"Deleted file: {file_path}")
                except Exception as e:
                    failed_files.append(f"{file_path}: {str(e)}")
                    logger.error(f"Failed to delete {file_path}: {e}")
    
    # 删除可能的JSON文件（cm和report）
    output_pt_dir = os.path.join(DATA_DIR, "output_pt")
    for suffix in ["_cm.json", "_report.json"]:
        json_file = os.path.join(output_pt_dir, f"{model_id}{suffix}")
        if os.path.exists(json_file):
            try:
                os.remove(json_file)
                deleted_files.append(json_file)
                logger.info(f"Deleted JSON file: {json_file}")
            except Exception as e:
                failed_files.append(f"{json_file}: {str(e)}")
                logger.error(f"Failed to delete {json_file}: {e}")
    
    # 从注册表移除
    if remove_entry(DATA_DIR, model_id):
        result = {
            "message": "Model deleted successfully",
            "model_id": model_id,
            "deleted_files": deleted_files
        }
        if failed_files:
            result["failed_files"] = failed_files
            result["warning"] = "Some files could not be deleted"
        return result
    else:
        raise HTTPException(500, "Failed to remove model from registry")


# 启动命令：
# uvicorn backend.main:app --reload --port 8000


