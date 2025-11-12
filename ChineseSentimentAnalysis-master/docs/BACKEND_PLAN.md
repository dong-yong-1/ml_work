## 结课项目后端与模型集成总体规划

本规划用于指导“中文情感分析（含传统 ML 与 PyTorch DL）”系统的后端与训练集成，实现参数可配置、训练监控、结果可视化与预测服务，供前端调用。

### 一、系统架构
```
Frontend (Vue/React)  <-->  Backend API (FastAPI/Flask)
                                   | 
                          Trainers & Runners
                          - PyTorch: train.py （mlp/cnn/lstm/bilstm）
                          - Sklearn: train_ml.py（nb/dt/knn/svm + TF-IDF）
                                   |
                           Artifacts & Datasets
                           data/input, data/output_pt, logs/*
```

- 前端通过表单配置训练参数，调用后端 `/api/train` 启动任务；通过 `/api/train/<job_id>/status` 轮询进度；训练完成后从 `/api/train/<job_id>/result` 获取历史与文件路径并绘图。
- 预测通过 `/api/predict`，后端加载最新或指定 `model_id` 的模型进行推断。

### 二、接口设计（草案）
- POST `/api/train`：启动训练（异步）
  - 请求体 JSON（示例，字段可选）
  ```json
  {
    "framework": "dl",               // dl | ml
    "algorithm": "bilstm",           // dl: mlp|cnn|lstm|bilstm; ml: nb|dt|knn|svm
    "seed": 42,
    "split_ratio": 0.2,              // 仅 ml: 若需自定义划分可扩展
    "epochs": 10, "batch_size": 64,  // dl
    "max_len": 70, "lr": 0.002,      // dl
    "min_freq": 2, "max_vocab": 50000, // dl 词表
    "ngram_max": 1, "max_features": 80000, // ml TF-IDF
    "train_path": "../data/input/training_set.txt",
    "val_path": "../data/input/validation_set.txt"
  }
  ```
  - 响应：`{ "job_id": "2025-01-01-120000-xyz" }`

- GET `/api/train/<job_id>/status`：返回状态与进度
  ```json
  { "status": "running", "epoch": 4, "epochs": 10, "message": "" }
  ```

- GET `/api/train/<job_id>/result`：训练结果与文件位置
  ```json
  {
    "status": "finished",
    "best_val_acc": 0.842,
    "history": { "train_loss": [...], "val_loss": [...], "val_acc": [...] },
    "model_meta": {
      "model_id": "bilstm_20250101_120000",
      "framework": "dl", "algorithm": "bilstm", "seed": 42
    },
    "artifacts": {
      "history_json": "/files/history_bilstm.json",
      "history_png": "/files/history_bilstm.png",
      "model_path": "/files/best_model_bilstm.pt"
    }
  }
  ```

- POST `/api/predict`：预测
  - 请求：`{ "model_id": "bilstm_20250101_120000", "texts": ["这电影真棒", "剧情拖沓"] }`
  - 响应：`{ "preds": [0,1], "probs": [[0.92,0.08],[0.23,0.77]] }`

- GET `/api/models`：列出已训练模型
  - 响应：`[{ "model_id":"...", "framework":"dl","algorithm":"bilstm","created_at":"...","best_val_acc":0.84 }]`

- GET `/api/metrics/<model_id>`：返回某模型历史与指标（便于复绘曲线）

- POST `/api/upload-dataset`（可选）：上传 TSV 数据集，存入 `data/input/custom/` 并返回路径。

> 说明：文件访问可通过 `/files/*` 静态路由映射 `data/output_pt/` 等目录。

### 三、参数与校验
- 通用：`seed`、`train_path`、`val_path`
- DL 专属：`algorithm`、`epochs`、`batch_size`、`max_len`、`lr`、`min_freq`、`max_vocab`
- ML 专属：`algorithm`、`ngram_max`、`min_df`、`max_features`、`grid`（是否网格搜索）
- 校验策略：
  - 值域检查（如 0<split_ratio<0.9, epochs 1~1000）
  - 路径可读性校验；字段互斥/依赖关系
  - 统一错误码与消息

### 四、训练调度与任务管理
- 简易方案：后台线程池（或 `concurrent.futures`），维护 `job_id -> 状态/进度/结果` 的内存索引；定时落盘 JSON 快照到 `logs/jobs/`。
- 状态：`queued/running/finished/failed/cancelled`；支持取消（可选）。
- 进度更新：DL 每个 epoch 写入；ML 训练完成后一次性写入。

### 五、模型与产物管理
- 产物位置：
  - DL：`data/output_pt/best_model_{algo}.pt`、`history_{algo}.json/png`
  - ML：`data/output_pt/ml_{algo}.joblib`、`tfidf_vectorizer.joblib`、`cm_{algo}.png`
- 模型登记：`models/index.json`（数组），记录 `model_id/framework/algorithm/params/best_val_acc/paths/created_at`
- 预测加载：按 `model_id` 定位模型与词表/向量器。

### 六、可视化数据提供
- 后端直接返回 `history` JSON（前端用 ECharts/Chart.js 绘图）
- 同时保存 PNG 快照，便于一键展示与下载

### 七、安全与资源控制
- CORS 配置；请求体大小限制；上传文件类型校验
- 训练并发上限、队列长度限制；超时与清理

### 八、日志与配置
- 统一 `settings.py` 或环境变量：数据/输出目录、并发限制、是否启用 GPU
- 结构化日志（JSON 行或标准日志），错误追踪到 job 上下文

### 九、里程碑与分工（后端视角）
1. 第一天：确定接口契约；创建 FastAPI 骨架与路由；接入 CORS/静态文件
2. 第二天：封装 DL/ML 训练函数为可调用 API；返回 history 与产物路径
3. 第三天：实现训练任务管理与状态查询；完善错误处理与参数校验
4. 第四天：完成预测接口（批量/置信度）；模型索引与列表接口
5. 第五天：联调前端；补充文档与最小 E2E 测试数据

### 十、落地清单（后端需交付）
- 代码：`backend/app.py`（或 `main.py`），`backend/services/train_dl.py`，`backend/services/train_ml.py`，`backend/services/infer.py`
- 文档：接口说明、参数示例、启动步骤
- 演示：最小数据跑通脚本与示例请求（cURL/HTTPie/Thunder Client）

---
备注：当前仓库已具备训练与预测脚本：
- PyTorch：`pytorch/train.py`、`pytorch/predict_pt.py`
- Sklearn：`pytorch/train_ml.py`、`pytorch/predict_ml.py`
后端只需封装调用并统一产物与索引格式即可。


