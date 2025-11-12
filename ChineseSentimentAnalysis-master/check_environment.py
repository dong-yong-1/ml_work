#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境检查脚本
用于验证项目运行所需的环境和依赖是否正确安装
"""

import sys
import os

def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"✓ Python 版本: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  ✗ Python 版本过低，需要 Python 3.8+")
        return False
    if version.major == 3 and version.minor >= 10:
        print("  ✓ Python 版本符合要求（推荐 3.10+）")
    else:
        print("  ⚠ Python 版本可用，但推荐使用 3.10+")
    return True

def check_package(package_name, import_name=None):
    """检查包是否安装"""
    if import_name is None:
        import_name = package_name
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"  ✓ {package_name}: {version}")
        return True
    except ImportError:
        print(f"  ✗ {package_name}: 未安装")
        return False

def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if os.path.exists(filepath):
        print(f"  ✓ {description}: 存在")
        return True
    else:
        print(f"  ✗ {description}: 不存在 ({filepath})")
        return False

def main():
    print("=" * 60)
    print("环境检查脚本")
    print("=" * 60)
    print()
    
    all_ok = True
    
    # 1. 检查 Python 版本
    print("1. Python 环境检查")
    print("-" * 60)
    if not check_python_version():
        all_ok = False
    print()
    
    # 2. 检查 PyTorch 相关依赖
    print("2. PyTorch 相关依赖检查")
    print("-" * 60)
    packages = [
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("tqdm", "tqdm"),
        ("jieba", "jieba"),
        ("matplotlib", "matplotlib"),
    ]
    for pkg_name, import_name in packages:
        if not check_package(pkg_name, import_name):
            all_ok = False
    print()
    
    # 3. 检查后端依赖
    print("3. 后端依赖检查")
    print("-" * 60)
    backend_packages = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("pydantic", "pydantic"),
    ]
    for pkg_name, import_name in backend_packages:
        if not check_package(pkg_name, import_name):
            all_ok = False
    print()
    
    # 4. 检查数据文件
    print("4. 数据文件检查")
    print("-" * 60)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_files = [
        (os.path.join(base_dir, "data", "input", "training_set.txt"), "训练集"),
        (os.path.join(base_dir, "data", "input", "validation_set.txt"), "验证集"),
    ]
    for filepath, desc in data_files:
        if not check_file_exists(filepath, desc):
            all_ok = False
    print()
    
    # 5. 检查关键目录
    print("5. 目录结构检查")
    print("-" * 60)
    dirs = [
        (os.path.join(base_dir, "pytorch"), "PyTorch 训练脚本目录"),
        (os.path.join(base_dir, "backend"), "后端服务目录"),
        (os.path.join(base_dir, "data", "output_pt"), "模型输出目录"),
    ]
    for dirpath, desc in dirs:
        if not check_file_exists(dirpath, desc):
            all_ok = False
    print()
    
    # 6. 检查 GPU 支持（可选）
    print("6. GPU 支持检查（可选）")
    print("-" * 60)
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA 可用")
            print(f"  ✓ CUDA 版本: {torch.version.cuda}")
            print(f"  ✓ GPU 设备数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  ✓ GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  ⚠ CUDA 不可用，将使用 CPU 训练（速度较慢）")
    except ImportError:
        print("  ✗ PyTorch 未安装，无法检查 GPU")
        all_ok = False
    print()
    
    # 总结
    print("=" * 60)
    if all_ok:
        print("✓ 环境检查通过！可以开始运行项目。")
        print()
        print("下一步：")
        print("1. 激活虚拟环境（conda activate python310 或 source venv/bin/activate）")
        print("2. 启动后端：cd backend && uvicorn main:app --reload --port 8000")
        print("3. 启动前端：cd front && npm run dev")
    else:
        print("✗ 环境检查未通过，请根据上述提示安装缺失的依赖。")
        print()
        print("安装命令：")
        print("1. PyTorch 依赖：pip install -r pytorch/requirements_pytorch.txt")
        print("2. 后端依赖：pip install -r backend/requirements_backend.txt")
    print("=" * 60)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())

