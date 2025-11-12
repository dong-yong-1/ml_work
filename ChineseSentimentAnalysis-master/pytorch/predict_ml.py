#!/usr/bin/env python3
# coding: utf-8

import argparse
import joblib
from dataset import tokenize


def parse_args():
    ap = argparse.ArgumentParser(description="Predict sentiment with sklearn model")
    ap.add_argument("--vectorizer", type=str, default="../data/output_pt/tfidf_vectorizer.joblib",
                    help="向量器路径，默认 ../data/output_pt/tfidf_vectorizer.joblib")
    ap.add_argument("--model", type=str, default="../data/output_pt/ml_svm.joblib",
                    help="模型路径，默认 ../data/output_pt/ml_svm.joblib")
    ap.add_argument("--text", type=str, default="这部电影真的很好看，演员演技在线",
                    help="中文评论文本（默认示例句子）")
    return ap.parse_args()


def main():
    args = parse_args()
    vec = joblib.load(args.vectorizer)
    clf = joblib.load(args.model)
    tokens = tokenize(args.text)
    text = " ".join(tokens)
    X = vec.transform([text])
    pred = int(clf.predict(X)[0])
    print(f"text: {args.text}")
    print(f"pred: {pred} (0=正向, 1=负向)")


if __name__ == "__main__":
    main()


