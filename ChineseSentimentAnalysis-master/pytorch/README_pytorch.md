## 中文情感分析（PyTorch 版，电影评论数据）

### 数据
- 位置：`../data/input/`
  - `training_set.txt`：TSV，第一列 label（0/1），第二列 sentence（已分词或原句均可）
  - `validation_set.txt`：同上

### 安装
```bash
cd ChineseSentimentAnalysis-master/pytorch
pip install -r requirements_pytorch.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 训练
```bash
cd ChineseSentimentAnalysis-master/pytorch
python train.py \
  --train_path ../data/input/training_set.txt \
  --val_path ../data/input/validation_set.txt \
  --save_dir ../data/output_pt \
  --model bilstm --max_len 70 --batch_size 64 --epochs 10 --plot
```

### 模型
- 模型：`BiLSTM + max-pool + Linear`，嵌入维度默认 200，类别数 2。
- 词表：从训练集构建，`min_freq=2`（可调）。

### 结果
- 最优模型保存在 `../data/output_pt/best_model.pt`，包含 `model_state` 和 `vocab`。

### 传统机器学习（sklearn）
使用 TF-IDF 特征，支持 `nb/dt/knn/svm`：
```bash
python train_ml.py \
  --train_path ../data/input/training_set.txt \
  --val_path ../data/input/validation_set.txt \
  --save_dir ../data/output_pt \
  --algo svm --grid
```
输出：
- 模型：`../data/output_pt/ml_<algo>.joblib`
- 向量器：`../data/output_pt/tfidf_vectorizer.joblib`
- 混淆矩阵：`../data/output_pt/cm_<algo>.png`


