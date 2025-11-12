#!/usr/bin/env python3
# coding: utf-8

import os
import json
import time
from typing import Dict, Any, List


def _registry_path(base_data_dir: str) -> str:
    out_dir = os.path.join(base_data_dir, "output_pt", "models")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "index.json")


def load_registry(base_data_dir: str) -> List[Dict[str, Any]]:
    path = _registry_path(base_data_dir)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_registry(base_data_dir: str, items: List[Dict[str, Any]]):
    path = _registry_path(base_data_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def add_entry(base_data_dir: str, item: Dict[str, Any]):
    items = load_registry(base_data_dir)
    items.insert(0, item)
    save_registry(base_data_dir, items)


def remove_entry(base_data_dir: str, model_id: str) -> bool:
    """删除模型注册项，返回是否成功"""
    items = load_registry(base_data_dir)
    original_len = len(items)
    items = [it for it in items if it.get("model_id") != model_id]
    if len(items) < original_len:
        save_registry(base_data_dir, items)
        return True
    return False


def update_entry(base_data_dir: str, model_id: str, updates: Dict[str, Any]) -> bool:
    """更新模型注册项，返回是否成功"""
    items = load_registry(base_data_dir)
    for item in items:
        if item.get("model_id") == model_id:
            item.update(updates)
            save_registry(base_data_dir, items)
            return True
    return False


