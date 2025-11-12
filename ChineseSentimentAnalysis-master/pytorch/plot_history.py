#!/usr/bin/env python3
# coding: utf-8

import os
import json
import argparse
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=str, required=True, help="history_*.json 路径")
    ap.add_argument("--save", type=str, default=None, help="保存图片路径（可选）")
    args = ap.parse_args()

    with open(args.history, "r", encoding="utf-8") as f:
        history = json.load(f)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.get("train_loss", []), label="train_loss")
    plt.plot(history.get("val_loss", []), label="val_loss")
    plt.legend(); plt.title("Loss")
    plt.subplot(1, 2, 2)
    plt.plot(history.get("val_acc", []), label="val_acc")
    plt.legend(); plt.title("Accuracy")
    plt.tight_layout()
    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f"Saved plot to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()


