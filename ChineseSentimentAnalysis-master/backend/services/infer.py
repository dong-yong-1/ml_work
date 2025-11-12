#!/usr/bin/env python3
# coding: utf-8

from typing import Tuple
import torch
import os
import sys

# 将项目根目录加入 sys.path，便于从 sibling 包导入（pytorch/*）
BASE_DIR = os.path.dirname(__file__)            # backend/services
ROOT_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pytorch.model import MLPClassifier, CNNTextClassifier, LSTMClassifier, BiLSTMClassifier  # type: ignore
from pytorch.dataset import tokenize  # type: ignore


def _normalize_path(path: str) -> str:
    """将 /files/... 路径转换为实际文件系统路径"""
    if path.startswith("/files/"):
        # 移除 /files/ 前缀，得到相对路径
        rel_path = path.replace("/files/", "").lstrip("/")
        # 转换为绝对路径
        return os.path.normpath(os.path.join(ROOT_DIR, "data", rel_path))
    # 如果是相对路径，也转换为绝对路径
    if not os.path.isabs(path):
        return os.path.normpath(os.path.join(ROOT_DIR, path.lstrip("./")))
    return path


def _load_vocab(vocab_dict):
    return {
        "token_to_id": vocab_dict["token_to_id"],
        "id_to_token": vocab_dict["id_to_token"],
        "pad_id": vocab_dict["pad_id"],
        "unk_id": vocab_dict["unk_id"],
    }


@torch.no_grad()
def predict_dl(text: str, model_path: str, arch: str = "bilstm"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 转换路径
    actual_path = _normalize_path(model_path)
    if not os.path.exists(actual_path):
        raise FileNotFoundError(f"Model file not found: {actual_path} (original: {model_path})")
    ckpt = torch.load(actual_path, map_location=device)
    vocab = _load_vocab(ckpt["vocab"])
    pad_id = vocab["pad_id"]
    vocab_size = len(vocab["id_to_token"])
    if arch == "mlp":
        model = MLPClassifier(vocab_size, pad_idx=pad_id)
    elif arch == "cnn":
        model = CNNTextClassifier(vocab_size, pad_idx=pad_id)
    elif arch == "lstm":
        model = LSTMClassifier(vocab_size, pad_idx=pad_id)
    else:
        model = BiLSTMClassifier(vocab_size, pad_idx=pad_id)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    tokens = tokenize(text)
    ids = [vocab["token_to_id"].get(t, vocab["unk_id"]) for t in tokens]
    max_len = 70
    ids = ids[-max_len:] + [pad_id] * max(0, max_len - len(ids))
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(inp)
    probs = torch.softmax(logits, dim=-1).cpu().tolist()[0]
    pred = int(torch.argmax(logits, dim=-1).item())
    return pred, probs


def predict_ml(text: str, model_path: str, vectorizer_path: str):
    import joblib
    from scipy.special import softmax

    # 转换路径
    actual_model_path = _normalize_path(model_path)
    actual_vec_path = _normalize_path(vectorizer_path)
    if not os.path.exists(actual_model_path):
        raise FileNotFoundError(f"Model file not found: {actual_model_path} (original: {model_path})")
    if not os.path.exists(actual_vec_path):
        raise FileNotFoundError(f"Vectorizer file not found: {actual_vec_path} (original: {vectorizer_path})")
    vec = joblib.load(actual_vec_path)
    clf = joblib.load(actual_model_path)
    tokens = tokenize(text)
    X = vec.transform([" ".join(tokens)])
    pred = int(clf.predict(X)[0])
    return pred


