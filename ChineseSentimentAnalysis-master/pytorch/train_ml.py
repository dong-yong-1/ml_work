#!/usr/bin/env python3
# coding: utf-8
"""
基于 sklearn 的传统机器学习情感分类器：
- 支持算法：朴素贝叶斯(nb)、决策树(dt)、KNN(knn)、SVM(svm)
- 特征：基于分词后的 TF-IDF（无需 fasttext）
"""

import os
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt

from dataset import load_tsv, tokenize


def parse_args():
    p = argparse.ArgumentParser(description="Chinese Sentiment Analysis (sklearn ML)")
    p.add_argument("--train_path", type=str, default="../data/input/training_set.txt")
    p.add_argument("--val_path", type=str, default="../data/input/validation_set.txt")
    p.add_argument("--save_dir", type=str, default="../data/output_pt")
    p.add_argument("--algo", type=str, default="svm", choices=["nb", "dt", "knn", "svm"])
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--max_features", type=int, default=80000)
    p.add_argument("--ngram_max", type=int, default=1)
    p.add_argument("--grid", action="store_true", help="对部分算法进行简单网格搜索")
    p.add_argument("--model_id", type=str, default="", help="模型ID，用于保存cm和report文件")
    return p.parse_args()


def build_vectorizer(min_df: int, max_features: int, ngram_max: int) -> TfidfVectorizer:
    # 传入已经分好词的文本（空格分隔）
    return TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        min_df=min_df,
        max_features=max_features,
        ngram_range=(1, ngram_max),
    )


def prepare_corpus(df: pd.DataFrame) -> Tuple[List[str], List[int]]:
    tokens_list = [tokenize(s) for s in df["sentence"].astype(str).tolist()]
    corpus = [" ".join(toks) for toks in tokens_list]
    labels = df["label"].astype(int).tolist()
    return corpus, labels


def pick_model(algo: str):
    if algo == "nb":
        return MultinomialNB(), {}
    if algo == "dt":
        return DecisionTreeClassifier(random_state=42), {"max_depth": [None, 10, 20, 30]}
    if algo == "knn":
        return KNeighborsClassifier(), {"n_neighbors": list(range(1, 21))}
    if algo == "svm":
        return SVC(kernel="rbf"), {"C": [1, 10, 100, 1000], "gamma": [1e-3, 1e-4]}
    raise ValueError("unsupported algo")


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # 加载数据文件，添加错误处理
    try:
        train_df = load_tsv(args.train_path)
        val_df = load_tsv(args.val_path)
    except Exception as e:
        print(f"Error loading data files: {e}")
        print(f"Train path: {args.train_path}")
        print(f"Val path: {args.val_path}")
        raise
    
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

    train_corpus, y_train = prepare_corpus(train_df)
    val_corpus, y_val = prepare_corpus(val_df)

    vectorizer = build_vectorizer(args.min_df, args.max_features, args.ngram_max)
    X_train = vectorizer.fit_transform(train_corpus)
    X_val = vectorizer.transform(val_corpus)
    print(f"TF-IDF shape: train {X_train.shape}, val {X_val.shape}")

    base_model, param_grid = pick_model(args.algo)
    if args.grid and param_grid:
        model = GridSearchCV(base_model, param_grid=param_grid, cv=5, n_jobs=-1, scoring="accuracy")
    else:
        model = base_model

    model.fit(X_train, y_train)
    if args.grid and hasattr(model, "best_params_"):
        print(f"Best params: {model.best_params_}")

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"{args.algo} accuracy: {acc:.4f}")
    report_str = classification_report(y_val, y_pred, digits=4, output_dict=False)
    print(report_str)
    # 保存分类报告为JSON
    report_dict = classification_report(y_val, y_pred, digits=4, output_dict=True)
    import json
    model_id_suffix = args.model_id if args.model_id else args.algo
    report_path = os.path.join(args.save_dir, f"{model_id_suffix}_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # 保存模型与向量器
    model_path = os.path.join(args.save_dir, f"ml_{args.algo}.joblib")
    vec_path = os.path.join(args.save_dir, "tfidf_vectorizer.joblib")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"Saved model to {model_path}")
    print(f"Saved vectorizer to {vec_path}")

    # 可选：绘制并保存混淆矩阵
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    # 保存混淆矩阵为JSON
    import json
    model_id_suffix = args.model_id if args.model_id else args.algo
    cm_json_path = os.path.join(args.save_dir, f"{model_id_suffix}_cm.json")
    with open(cm_json_path, "w", encoding="utf-8") as f:
        json.dump({"matrix": cm.tolist(), "labels": [0, 1]}, f, ensure_ascii=False, indent=2)
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix ({args.algo})")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["0", "1"])
    plt.yticks(tick_marks, ["0", "1"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    cm_path = os.path.join(args.save_dir, f"cm_{args.algo}.png")
    plt.savefig(cm_path, dpi=150)
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()


