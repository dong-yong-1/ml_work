# 中文情感分析项目

基于深度学习与机器学习的中文情感分析系统，支持多种算法，提供完整的Web界面。

## 项目结构

```
dyy/
├── ChineseSentimentAnalysis-master/  # 主项目目录
│   ├── backend/                      # FastAPI 后端
│   ├── pytorch/                      # PyTorch 训练脚本
│   ├── front/                        # Vue 3 前端
│   └── data/                         # 数据目录
├── 项目运行指南.md                    # 运行指南
├── 快速启动指南.md                    # 快速启动
└── PPT汇报大纲.md                    # PPT大纲
```

## 快速开始

详细说明请参考：
- [项目运行指南.md](项目运行指南.md)
- [快速启动指南.md](快速启动指南.md)

## Git 使用

### 查看状态
```bash
git status
```

### 添加文件
```bash
git add .
```

### 提交更改
```bash
git commit -m "提交信息"
```

### 推送到远程仓库

如果还没有设置远程仓库，先添加：
```bash
git remote add origin <你的仓库URL>
```

然后推送：
```bash
git push -u origin master
```

### 查看提交历史
```bash
git log --oneline
```

## 注意事项

- 大文件（模型文件、训练结果）已通过 `.gitignore` 排除
- 数据文件（训练集、验证集）已包含在仓库中
- 如需上传模型文件，请使用 Git LFS

