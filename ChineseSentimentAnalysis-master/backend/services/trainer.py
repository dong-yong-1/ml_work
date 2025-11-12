#!/usr/bin/env python3
# coding: utf-8

from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import threading
import time
import json
import os
import subprocess
import sys
import shutil
from .model_registry import add_entry


@dataclass
class DLTrainParams:
    algorithm: str = "bilstm"
    seed: int = 42
    epochs: int = 3
    batch_size: int = 64
    max_len: int = 70
    lr: float = 2e-3
    min_freq: int = 2
    max_size: int = 50000
    train_path: str = "../data/input/training_set.txt"
    val_path: str = "../data/input/validation_set.txt"


@dataclass
class MLTrainParams:
    algorithm: str = "svm"
    min_df: int = 2
    max_features: int = 80000
    ngram_max: int = 1
    grid: bool = False
    train_path: str = "../data/input/training_set.txt"
    val_path: str = "../data/input/validation_set.txt"


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _set(self, job_id: str, data: Dict[str, Any]):
        with self._lock:
            self._jobs[job_id] = {**self._jobs.get(job_id, {}), **data}

    def get_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return {"status": job.get("status", "unknown"), "message": job.get("message", "")}

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "finished":
                return None
            return job.get("result", {})

    def run_dl_job(self, job_id: str, params: DLTrainParams):
        self._set(job_id, {"status": "running", "message": "dl training started"})
        try:
            # 创建进度文件路径
            base_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "output_pt"))
            os.makedirs(base_dir, exist_ok=True)
            progress_file = os.path.join(base_dir, f"progress_{job_id}.json")
            
            # 调用现有训练脚本（简化集成），将参数映射到 CLI
            cmd = [
                sys.executable, "../pytorch/train.py",
                "--model", params.algorithm,
                "--epochs", str(params.epochs),
                "--batch_size", str(params.batch_size),
                "--max_len", str(params.max_len),
                "--lr", str(params.lr),
                "--train_path", params.train_path,
                "--val_path", params.val_path,
                "--seed", str(params.seed),
                "--plot",
                "--progress_file", progress_file,
            ]
            # 启动训练进程（异步执行）
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                  text=True, cwd=os.path.dirname(__file__) + "/..", bufsize=1)
            
            # 存储错误输出
            error_output = []
            
            # 在后台线程中读取stderr
            def read_stderr():
                import time as time_module
                while proc.poll() is None:
                    try:
                        line = proc.stderr.readline()
                        if line:
                            error_output.append(line.strip())
                            # 如果错误信息包含关键错误，立即更新状态
                            if "Error" in line or "Traceback" in line or "Exception" in line:
                                error_msg = "\n".join(error_output[-10:])  # 只保留最后10行
                                self._set(job_id, {
                                    "status": "failed",
                                    "message": f"训练出错: {error_msg[-500:]}"  # 只保留最后500字符
                                })
                    except Exception:
                        pass
                    time_module.sleep(0.1)
            
            # 在后台线程中读取进度文件并更新状态
            def monitor_progress():
                import time as time_module
                while proc.poll() is None:
                    try:
                        if os.path.exists(progress_file):
                            with open(progress_file, "r", encoding="utf-8") as f:
                                progress = json.load(f)
                                epoch = progress.get("current_epoch", 0)
                                total_epochs = progress.get("total_epochs", 0)
                                batch_idx = progress.get("batch_idx", 0)
                                total_batches = progress.get("total_batches", 0)
                                train_loss = progress.get("train_loss", 0)
                                val_loss = progress.get("val_loss")
                                val_acc = progress.get("val_acc")
                                status = progress.get("status", "training")
                                
                                if status == "epoch_complete":
                                    msg = f"Epoch {epoch}/{total_epochs} 完成: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
                                elif status == "training":
                                    progress_pct = (epoch - 1) / total_epochs * 100 + (batch_idx / total_batches) / total_epochs * 100
                                    msg = f"Epoch {epoch}/{total_epochs}, Batch {batch_idx}/{total_batches} ({progress_pct:.1f}%): train_loss={train_loss:.4f}"
                                else:
                                    msg = f"训练中: Epoch {epoch}/{total_epochs}"
                                
                                self._set(job_id, {
                                    "status": "running",
                                    "message": msg,
                                    "progress": {
                                        "epoch": epoch,
                                        "total_epochs": total_epochs,
                                        "batch_idx": batch_idx,
                                        "total_batches": total_batches,
                                        "train_loss": train_loss,
                                        "val_loss": val_loss,
                                        "val_acc": val_acc,
                                        "status": status
                                    }
                                })
                    except Exception:
                        pass
                    time_module.sleep(0.5)  # 每0.5秒检查一次
            
            import threading
            stderr_thread = threading.Thread(target=read_stderr, daemon=True)
            stderr_thread.start()
            monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
            monitor_thread.start()
            
            # 等待进程完成
            stdout, stderr = proc.communicate()
            # 合并实时读取的错误和最终的错误
            all_errors = "\n".join(error_output) + "\n" + (stderr if stderr else "")
            if proc.returncode != 0:
                error_msg = all_errors[-2000:] if all_errors else "Training failed"
                print(f"Training error: {error_msg}")  # 打印到后端日志
                raise RuntimeError(error_msg)
            
            # 清理进度文件
            try:
                if os.path.exists(progress_file):
                    os.remove(progress_file)
            except Exception:
                pass
            # 约定产物位置
            base_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "output_pt"))
            os.makedirs(base_dir, exist_ok=True)
            # 源文件（训练脚本生成的默认文件名）
            src_hist_json = os.path.join(base_dir, f"history_{params.algorithm}.json")
            src_hist_png = os.path.join(base_dir, f"history_{params.algorithm}.png")
            src_model = os.path.join(base_dir, f"best_model_{params.algorithm}.pt")
            # 复制到带唯一ID的新文件
            ts = int(time.time())
            model_id = f"{params.algorithm}_{ts}"
            dst_hist_json = os.path.join(base_dir, f"{model_id}_history.json")
            dst_hist_png = os.path.join(base_dir, f"{model_id}_history.png")
            dst_model = os.path.join(base_dir, f"{model_id}.pt")
            for s, d in [(src_hist_json, dst_hist_json), (src_hist_png, dst_hist_png), (src_model, dst_model)]:
                if os.path.exists(s):
                    shutil.copyfile(s, d)
            # 读取最佳准确率
            best_val_acc = 0.0
            if os.path.exists(dst_hist_json):
                try:
                    with open(dst_hist_json, "r", encoding="utf-8") as f:
                        hist = json.load(f)
                        if "val_acc" in hist and len(hist["val_acc"]) > 0:
                            best_val_acc = max(hist["val_acc"])
                except Exception:
                    pass
            # 写入登记
            add_entry(
                base_data_dir=os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data")),
                item={
                    "model_id": model_id,
                    "framework": "dl",
                    "algorithm": params.algorithm,
                    "best_val_acc": best_val_acc,
                    "created_at": ts,
                    "artifacts": {
                        "history_json": f"/files/output_pt/{os.path.basename(dst_hist_json)}",
                        "history_png": f"/files/output_pt/{os.path.basename(dst_hist_png)}",
                        "model_path": f"/files/output_pt/{os.path.basename(dst_model)}"
                    }
                }
            )
            # 读取历史数据
            history = None
            if os.path.exists(dst_hist_json):
                try:
                    with open(dst_hist_json, "r", encoding="utf-8") as f:
                        history = json.load(f)
                except Exception:
                    pass
            # 读取stdout内容（proc.stdout是文件对象，需要先读取）
            stdout_tail = ""
            if stdout:
                stdout_tail = stdout[-2000:] if len(stdout) > 2000 else stdout
            
            result = {
                "framework": "dl",
                "algorithm": params.algorithm,
                "model_id": model_id,
                "best_val_acc": best_val_acc,
                "history": history,  # 直接包含历史数据
                "artifacts": {
                    "history_json": f"/files/output_pt/{os.path.basename(dst_hist_json)}",
                    "history_png": f"/files/output_pt/{os.path.basename(dst_hist_png)}",
                    "model_path": f"/files/output_pt/{os.path.basename(dst_model)}",
                },
                "stdout_tail": stdout_tail,
            }
            self._set(job_id, {"status": "finished", "result": result})
        except Exception as e:
            self._set(job_id, {"status": "failed", "message": str(e)})

    def run_ml_job(self, job_id: str, params: MLTrainParams):
        self._set(job_id, {"status": "running", "message": "ml training started"})
        try:
            ts = int(time.time())
            model_id = f"ml_{params.algorithm}_{ts}"
            cmd = [
                sys.executable, "../pytorch/train_ml.py",
                "--algo", params.algorithm,
                "--train_path", params.train_path,
                "--val_path", params.val_path,
                "--min_df", str(params.min_df),
                "--max_features", str(params.max_features),
                "--ngram_max", str(params.ngram_max),
                "--model_id", model_id,  # 传递model_id用于保存cm和report
            ]
            if params.grid:
                cmd.append("--grid")
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(__file__) + "/..")
            stdout = proc.stdout if proc.stdout else ""
            stderr = proc.stderr if proc.stderr else ""
            if proc.returncode != 0:
                error_msg = stderr[-2000:] if len(stderr) > 2000 else stderr
                raise RuntimeError(error_msg if error_msg else "Training failed")
            base_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "output_pt"))
            os.makedirs(base_dir, exist_ok=True)
            # 源文件名（训练脚本用算法名保存的）
            src_model = os.path.join(base_dir, f"ml_{params.algorithm}.joblib")
            src_vec = os.path.join(base_dir, "tfidf_vectorizer.joblib")
            src_cm = os.path.join(base_dir, f"cm_{params.algorithm}.png")
            # 目标文件（用model_id重命名）
            dst_model = os.path.join(base_dir, f"{model_id}.joblib")
            dst_vec = os.path.join(base_dir, f"{model_id}_vectorizer.joblib")
            dst_cm = os.path.join(base_dir, f"{model_id}_cm.png")
            # 复制需要重命名的文件
            for s, d in [(src_model, dst_model), (src_vec, dst_vec), (src_cm, dst_cm)]:
                if os.path.exists(s) and s != d:  # 确保源和目标不同
                    shutil.copyfile(s, d)
            # JSON文件（cm和report）训练脚本已经用model_id保存了，不需要复制
            # 只需要确认它们存在即可
            # 从分类报告中提取准确率
            best_val_acc = 0.0
            try:
                # 尝试从分类报告JSON文件中读取准确率
                report_json_path = os.path.join(base_dir, f"{model_id}_report.json")
                if os.path.exists(report_json_path):
                    with open(report_json_path, "r", encoding="utf-8") as f:
                        report = json.load(f)
                        best_val_acc = report.get("accuracy", 0.0)
                # 如果JSON文件不存在，尝试从stdout中提取
                if best_val_acc == 0.0 and stdout:
                    import re
                    # 匹配 "{algo} accuracy: 0.6572" 格式
                    acc_match = re.search(rf"{params.algorithm}\s+accuracy:\s+([\d.]+)", stdout)
                    if acc_match:
                        best_val_acc = float(acc_match.group(1))
            except Exception as e:
                print(f"Failed to extract accuracy: {e}")
                pass
            # JSON文件路径（训练脚本已用model_id保存）
            cm_json_path = os.path.join(base_dir, f"{model_id}_cm.json")
            report_json_path = os.path.join(base_dir, f"{model_id}_report.json")
            artifacts = {
                "model_path": f"/files/output_pt/{os.path.basename(dst_model)}",
                "vectorizer_path": f"/files/output_pt/{os.path.basename(dst_vec)}",
                "cm_png": f"/files/output_pt/{os.path.basename(dst_cm)}"
            }
            # 如果JSON文件存在，也添加到artifacts
            if os.path.exists(cm_json_path):
                artifacts["cm_json"] = f"/files/output_pt/{os.path.basename(cm_json_path)}"
            if os.path.exists(report_json_path):
                artifacts["report_json"] = f"/files/output_pt/{os.path.basename(report_json_path)}"
            # 写入登记
            add_entry(
                base_data_dir=os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data")),
                item={
                    "model_id": model_id,
                    "framework": "ml",
                    "algorithm": params.algorithm,
                    "best_val_acc": best_val_acc,
                    "created_at": ts,
                    "artifacts": artifacts
                }
            )
            result = {
                "framework": "ml",
                "algorithm": params.algorithm,
                "model_id": model_id,
                "best_val_acc": best_val_acc,
                "artifacts": artifacts,  # 使用上面构建的完整artifacts
                "stdout_tail": stdout[-2000:] if stdout and len(stdout) > 2000 else (stdout if stdout else ""),
            }
            self._set(job_id, {"status": "finished", "result": result})
        except Exception as e:
            self._set(job_id, {"status": "failed", "message": str(e)})


