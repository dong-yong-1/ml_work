#!/usr/bin/env python3
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPClassifier(nn.Module):
    """
    简单 MLP：对嵌入求平均 -> 全连接 -> 分类
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        num_classes: int = 2,
        pad_idx: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids):
        # input_ids: [B, T]
        emb = self.embedding(input_ids)  # [B, T, E]
        mask = (input_ids != self.pad_idx).unsqueeze(-1)  # [B, T, 1]
        emb = emb * mask  # zero out pad
        lengths = mask.sum(dim=1).clamp(min=1)  # [B, 1]
        mean_emb = emb.sum(dim=1) / lengths  # [B, E]
        x = self.dropout(F.relu(self.fc1(mean_emb)))
        logits = self.fc2(x)
        return logits


class CNNTextClassifier(nn.Module):
    """
    TextCNN：多窗口卷积 + 全局最大池化
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        num_classes: int = 2,
        pad_idx: int = 0,
        num_filters: int = 128,
        kernel_sizes=(3, 4, 5),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids):
        # [B, T] -> [B, E, T]
        x = self.embedding(input_ids).transpose(1, 2)
        conv_outs = [F.relu(conv(x)) for conv in self.convs]  # list of [B, F, T']
        pooled = [F.max_pool1d(c, kernel_size=c.size(2)).squeeze(2) for c in conv_outs]  # [B, F]
        cat = torch.cat(pooled, dim=1)  # [B, F*len(K)]
        logits = self.fc(self.dropout(cat))
        return logits


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        hidden_size: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        pad_idx: int = 0,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids):
        # input_ids: [B, T]
        x = self.embedding(input_ids)  # [B, T, E]
        out, _ = self.lstm(x)  # [B, T, 2H]
        # 池化（max-pool）聚合
        pooled, _ = torch.max(out, dim=1)  # [B, 2H]
        logits = self.fc(self.dropout(pooled))  # [B, C]
        return logits


class LSTMClassifier(nn.Module):
    """
    单向 LSTM + max-pool
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        hidden_size: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        pad_idx: int = 0,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        out, _ = self.lstm(x)  # [B, T, H]
        pooled, _ = torch.max(out, dim=1)  # [B, H]
        logits = self.fc(self.dropout(pooled))
        return logits


