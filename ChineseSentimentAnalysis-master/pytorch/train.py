#!/usr/bin/env python3
# coding: utf-8

import os
import math
import time
import argparse
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report

from dataset import make_loaders
from model import BiLSTMClassifier, LSTMClassifier, MLPClassifier, CNNTextClassifier
import json
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="Chinese Sentiment Analysis (PyTorch, BiLSTM)")
    p.add_argument("--train_path", type=str, default="../data/input/training_set.txt")
    p.add_argument("--val_path", type=str, default="../data/input/validation_set.txt")
    p.add_argument("--save_dir", type=str, default="../data/output_pt")
    p.add_argument("--max_len", type=int, default=70)
    p.add_argument("--min_freq", type=int, default=2)
    p.add_argument("--max_size", type=int, default=50000)
    p.add_argument("--embed_dim", type=int, default=200)
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", type=str, default="bilstm", choices=["mlp", "cnn", "lstm", "bilstm"])
    p.add_argument("--plot", action="store_true", help="训练结束后绘制损失/准确率曲线")
    p.add_argument("--progress_file", type=str, default="", help="进度文件路径，用于实时显示训练进度")
    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    model.eval()
    all_labels, all_preds = [], []
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    for input_ids, labels in loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        logits = model(input_ids)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=-1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def train():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # 加载数据，添加错误处理
    try:
        print(f"Loading data from: train_path={args.train_path}, val_path={args.val_path}")
        print(f"Train path exists: {os.path.exists(args.train_path)}")
        print(f"Val path exists: {os.path.exists(args.val_path)}")
        
        train_loader, val_loader, vocab = make_loaders(
            train_path=args.train_path,
            val_path=args.val_path,
            batch_size=args.batch_size,
            max_len=args.max_len,
            min_freq=args.min_freq,
            max_size=args.max_size,
            num_workers=0,
        )
        print(f"Data loaded successfully: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")
    except Exception as e:
        import traceback
        error_msg = f"Error creating data loaders: {e}\n"
        error_msg += f"Train path: {args.train_path}\n"
        error_msg += f"Val path: {args.val_path}\n"
        error_msg += f"Traceback:\n{traceback.format_exc()}"
        print(error_msg, file=sys.stderr)  # 输出到stderr
        raise
    print(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}, "
          f"Vocab size: {len(vocab.id_to_token)}")

    device = torch.device(args.device)
    if args.model == "mlp":
        model = MLPClassifier(
            vocab_size=len(vocab.id_to_token),
            embed_dim=args.embed_dim,
            num_classes=2,
            pad_idx=vocab.pad_id,
            hidden_dim=args.hidden_size,
            dropout=args.dropout,
        )
    elif args.model == "cnn":
        model = CNNTextClassifier(
            vocab_size=len(vocab.id_to_token),
            embed_dim=args.embed_dim,
            num_classes=2,
            pad_idx=vocab.pad_id,
            num_filters=args.hidden_size,
            dropout=args.dropout,
        )
    elif args.model == "lstm":
        model = LSTMClassifier(
            vocab_size=len(vocab.id_to_token),
            embed_dim=args.embed_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_classes=2,
            pad_idx=vocab.pad_id,
            dropout=args.dropout,
        )
    else:
        model = BiLSTMClassifier(
            vocab_size=len(vocab.id_to_token),
            embed_dim=args.embed_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_classes=2,
            pad_idx=vocab.pad_id,
            dropout=args.dropout,
        )
    model = model.to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    best_path = os.path.join(args.save_dir, f"best_model_{args.model}.pt")
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    # 进度文件路径
    progress_file = args.progress_file if args.progress_file else None

    def write_progress(epoch, current_epoch, total_epochs, batch_idx, total_batches, train_loss, val_loss=None, val_acc=None, best_val_acc=None, status="training"):
        """写入进度信息到文件"""
        if progress_file:
            progress_data = {
                "epoch": epoch,
                "current_epoch": current_epoch,
                "total_epochs": total_epochs,
                "batch_idx": batch_idx,
                "total_batches": total_batches,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "best_val_acc": best_val_acc,
                "status": status,
                "timestamp": time.time()
            }
            try:
                with open(progress_file, "w", encoding="utf-8") as f:
                    json.dump(progress_data, f, ensure_ascii=False)
            except Exception:
                pass  # 忽略写入错误

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_batches = len(train_loader)
        with tqdm(total=total_batches, desc=f"Epoch {epoch}/{args.epochs}", ncols=100) as pbar:
            for batch_idx, (input_ids, labels) in enumerate(train_loader):
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                logits = model(input_ids)
                loss = loss_fn(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * labels.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                pbar.update(1)
                # 每10个batch或最后一个batch更新进度
                if batch_idx % 10 == 0 or batch_idx == total_batches - 1:
                    current_loss = epoch_loss / ((batch_idx + 1) * labels.size(0))
                    write_progress(epoch, epoch, args.epochs, batch_idx + 1, total_batches, current_loss, status="training")
        train_loss = epoch_loss / len(train_loader.dataset)
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"\nEpoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_acc"].append(round(val_acc, 6))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state": model.state_dict(), "vocab": vocab.__dict__}, best_path)
            print(f"Saved best model to {best_path}")
        # 更新epoch结束后的进度
        write_progress(epoch, epoch, args.epochs, total_batches, total_batches, train_loss, val_loss, val_acc, best_val_acc, status="epoch_complete")

    print(f"Best val acc: {best_val_acc:.4f}")
    # 标记训练完成
    if progress_file:
        write_progress(args.epochs, args.epochs, args.epochs, len(train_loader), len(train_loader), 
                     history["train_loss"][-1] if history["train_loss"] else 0,
                     history["val_loss"][-1] if history["val_loss"] else None,
                     history["val_acc"][-1] if history["val_acc"] else None,
                     best_val_acc, status="completed")
    hist_path = os.path.join(args.save_dir, f"history_{args.model}.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"Saved history to {hist_path}")

    if args.plot:
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.plot(history["train_loss"], label="train_loss")
        plt.plot(history["val_loss"], label="val_loss")
        plt.legend(); plt.title("Loss")
        plt.subplot(1,2,2)
        plt.plot(history["val_acc"], label="val_acc")
        plt.legend(); plt.title("Accuracy")
        plt.tight_layout()
        plot_path = os.path.join(args.save_dir, f"history_{args.model}.png")
        plt.savefig(plot_path, dpi=150)
        print(f"Saved plot to {plot_path}")
    return 0


if __name__ == "__main__":
    train()


