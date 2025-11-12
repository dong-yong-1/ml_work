#!/usr/bin/env python3
# coding: utf-8

import os
import argparse
import torch
from model import MLPClassifier, CNNTextClassifier, LSTMClassifier, BiLSTMClassifier
from dataset import tokenize, Vocab


def load_vocab(vocab_dict) -> Vocab:
    # 训练时保存的是 vocab.__dict__
    return Vocab(
        token_to_id=vocab_dict["token_to_id"],
        id_to_token=vocab_dict["id_to_token"],
        pad_id=vocab_dict["pad_id"],
        unk_id=vocab_dict["unk_id"],
    )


def build_model(model_name: str, vocab_size: int, pad_id: int, embed_dim=200, hidden_size=128, num_layers=1, dropout=0.3):
    if model_name == "mlp":
        return MLPClassifier(vocab_size, embed_dim=embed_dim, num_classes=2, pad_idx=pad_id, hidden_dim=hidden_size, dropout=dropout)
    if model_name == "cnn":
        return CNNTextClassifier(vocab_size, embed_dim=embed_dim, num_classes=2, pad_idx=pad_id, num_filters=hidden_size, dropout=dropout)
    if model_name == "lstm":
        return LSTMClassifier(vocab_size, embed_dim=embed_dim, hidden_size=hidden_size, num_layers=num_layers, num_classes=2, pad_idx=pad_id, dropout=dropout)
    return BiLSTMClassifier(vocab_size, embed_dim=embed_dim, hidden_size=hidden_size, num_layers=num_layers, num_classes=2, pad_idx=pad_id, dropout=dropout)


def parse_args():
    ap = argparse.ArgumentParser(description="Predict sentiment with PyTorch model")
    # 允许直接使用默认值，便于快速调试；也可通过参数覆盖
    ap.add_argument("--model_file", type=str, default="../data/output_pt/best_model_bilstm.pt",
                    help="模型路径，默认 ../data/output_pt/best_model_bilstm.pt")
    ap.add_argument("--text", type=str, default="这部电影真的很好看，演员演技在线",
                    help="中文评论文本（默认示例句子）")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_len", type=int, default=70)
    ap.add_argument("--arch", type=str, default="bilstm", choices=["mlp", "cnn", "lstm", "bilstm"])
    return ap.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.model_file, map_location=device)
    vocab = load_vocab(ckpt["vocab"])
    model = build_model(args.arch, vocab_size=len(vocab.id_to_token), pad_id=vocab.pad_id).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tokens = tokenize(args.text)
    ids = vocab.encode(tokens)[-args.max_len:]
    if len(ids) < args.max_len:
        ids = ids + [vocab.pad_id] * (args.max_len - len(ids))
    import torch as _torch
    inp = _torch.tensor([ids], dtype=_torch.long, device=device)
    logits = model(inp)
    pred = int(_torch.argmax(logits, dim=-1).item())
    print(f"text: {args.text}")
    print(f"pred: {pred} (0=正向, 1=负向)")


if __name__ == "__main__":
    main()


