#!/usr/bin/env python3
# coding: utf-8

import os
import jieba
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader


def load_tsv(path: str) -> pd.DataFrame:
    """
    加载TSV格式的数据文件
    
    Args:
        path: 文件路径（字符串）或文件对象
    
    Returns:
        DataFrame with columns: label, sentence
    """
    # 处理文件对象的情况
    if hasattr(path, 'read'):
        # 如果传入的是文件对象，需要先重置文件指针
        if hasattr(path, 'seek'):
            path.seek(0)
        # 读取文件内容为字符串
        try:
            content = path.read()
            if isinstance(content, bytes):
                # 如果是二进制内容，尝试解码
                try:
                    content = content.decode('utf-8')
                except UnicodeDecodeError:
                    content = content.decode('gbk')
        except Exception as e:
            raise ValueError(f"Failed to read from file object: {e}")
        # 使用StringIO创建字符串流
        import io
        path = io.StringIO(content)
        # 现在path是StringIO对象，可以传递给pandas
        try:
            df = pd.read_csv(path, sep="\t", header=None, names=["label", "sentence"], encoding="utf-8")
        except Exception as e:
            raise ValueError(f"Failed to load TSV file from file object: {e}")
    elif isinstance(path, str):
        # 检查文件是否存在
        if not os.path.exists(path):
            raise FileNotFoundError(f"Data file not found: {path}")
        
        try:
            df = pd.read_csv(path, sep="\t", header=None, names=["label", "sentence"], encoding="utf-8")
        except UnicodeDecodeError:
            # 如果UTF-8读取失败，尝试GBK编码
            try:
                df = pd.read_csv(path, sep="\t", header=None, names=["label", "sentence"], encoding="gbk")
            except Exception as e:
                raise ValueError(f"Failed to load TSV file with GBK encoding from {path}: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load TSV file from {path}: {e}")
    else:
        raise TypeError(f"Expected string path or file object, got {type(path)}")
    
    # 验证DataFrame格式
    if len(df.columns) != 2:
        raise ValueError(f"Expected 2 columns (label, sentence), got {len(df.columns)} columns")
    
    if df.empty:
        file_info = path if isinstance(path, str) else f"file object ({type(path)})"
        raise ValueError(f"Data file is empty: {file_info}")
    
    return df


def tokenize(text: str) -> List[str]:
    text = str(text).strip()
    if not text:
        return []
    # 输入数据多为已空格分词，这里统一：若已含空格则直接 split，否则用 jieba 切分
    if " " in text:
        return [tok for tok in text.split(" ") if tok]
    return [tok for tok in jieba.cut(text) if tok.strip()]


@dataclass
class Vocab:
    token_to_id: Dict[str, int]
    id_to_token: List[str]
    pad_id: int
    unk_id: int

    @classmethod
    def build(cls, token_lists: List[List[str]], min_freq: int = 2, max_size: int = 50000) -> "Vocab":
        from collections import Counter
        counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        # 预留特殊符号
        specials = ["<pad>", "<unk>"]
        most_common = [w for w, c in counter.most_common() if c >= min_freq]
        if max_size is not None:
            most_common = most_common[: max(0, max_size - len(specials))]
        id_to_token = specials + most_common
        token_to_id = {t: i for i, t in enumerate(id_to_token)}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token, pad_id=0, unk_id=1)

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.token_to_id.get(t, self.unk_id) for t in tokens]


class CLSentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_len: int = 70):
        self.vocab = vocab
        self.max_len = max_len
        # 确保df是DataFrame，不是文件对象
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df)}")
        # 确保DataFrame有正确的列
        if "label" not in df.columns or "sentence" not in df.columns:
            raise ValueError(f"DataFrame must have 'label' and 'sentence' columns, got: {df.columns.tolist()}")
        self.labels = df["label"].astype(int).tolist()
        self.tokens = [tokenize(s) for s in df["sentence"].astype(str).tolist()]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int):
        ids = self.vocab.encode(self.tokens[idx])[-self.max_len:]  # 截取后部
        length = len(ids)
        if length < self.max_len:
            ids = ids + [self.vocab.pad_id] * (self.max_len - length)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


def build_vocab_from_dfs(train_df: pd.DataFrame, min_freq: int = 2, max_size: int = 50000) -> Vocab:
    """
    从训练DataFrame构建词汇表
    
    Args:
        train_df: 训练集DataFrame
        min_freq: 最小词频
        max_size: 最大词表大小
    
    Returns:
        Vocab对象
    """
    # 确保传入的是DataFrame
    if not isinstance(train_df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(train_df)}")
    # 确保DataFrame有正确的列
    if "sentence" not in train_df.columns:
        raise ValueError(f"DataFrame must have 'sentence' column, got: {train_df.columns.tolist()}")
    
    token_lists = [tokenize(s) for s in train_df["sentence"].astype(str).tolist()]
    return Vocab.build(token_lists, min_freq=min_freq, max_size=max_size)


def make_loaders(
    train_path: str,
    val_path: str,
    batch_size: int = 64,
    max_len: int = 70,
    min_freq: int = 2,
    max_size: int = 50000,
    num_workers: int = 0,
):
    """
    创建数据加载器
    
    Args:
        train_path: 训练集文件路径
        val_path: 验证集文件路径
        batch_size: 批次大小
        max_len: 最大序列长度
        min_freq: 最小词频
        max_size: 最大词表大小
        num_workers: DataLoader工作进程数
    
    Returns:
        train_loader, val_loader, vocab
    """
    # 加载数据文件
    import sys
    try:
        print(f"Loading train data from: {train_path} (type: {type(train_path)})", file=sys.stderr)
        train_df = load_tsv(train_path)
        print(f"Train data loaded: {type(train_df)}, shape: {train_df.shape if hasattr(train_df, 'shape') else 'N/A'}", file=sys.stderr)
        
        print(f"Loading val data from: {val_path} (type: {type(val_path)})", file=sys.stderr)
        val_df = load_tsv(val_path)
        print(f"Val data loaded: {type(val_df)}, shape: {val_df.shape if hasattr(val_df, 'shape') else 'N/A'}", file=sys.stderr)
    except Exception as e:
        import traceback
        error_msg = f"Failed to load data files: {e}\n"
        error_msg += f"Train path: {train_path} (type: {type(train_path)})\n"
        error_msg += f"Val path: {val_path} (type: {type(val_path)})\n"
        error_msg += f"Traceback:\n{traceback.format_exc()}"
        print(error_msg, file=sys.stderr)
        raise RuntimeError(f"Failed to load data files: {e}")
    
    # 验证返回的是DataFrame
    if not isinstance(train_df, pd.DataFrame):
        error_msg = f"load_tsv returned {type(train_df)}, expected DataFrame for train_path: {train_path}"
        print(error_msg, file=sys.stderr)
        raise TypeError(error_msg)
    if not isinstance(val_df, pd.DataFrame):
        error_msg = f"load_tsv returned {type(val_df)}, expected DataFrame for val_path: {val_path}"
        print(error_msg, file=sys.stderr)
        raise TypeError(error_msg)
    
    # 构建词汇表
    vocab = build_vocab_from_dfs(train_df, min_freq=min_freq, max_size=max_size)
    
    # 创建数据集
    train_set = CLSentimentDataset(train_df, vocab=vocab, max_len=max_len)
    val_set = CLSentimentDataset(val_df, vocab=vocab, max_len=max_len)
    
    # 创建数据加载器
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, vocab


