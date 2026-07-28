#!/usr/bin/env python
"""
MNIST 99.9%+ 冲刺训练脚本

优化策略:
- 数据增强 (随机旋转、平移、缩放)
- Label smoothing (0.1)
- 较大模型容量 (field_channels=6, feature_channels=12)
- 30 epochs + cosine学习率调度
- AdamW优化器 (lr=3e-3, weight_decay=1e-2)
- 场演化: micro(6步) + meso(4步) + macro(2步)
- KAN隐藏层: [32, 16]

使用方法:
    python -m oafes.examples.mnist_999
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oafes.examples.mnist_example import main as mnist_main
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="OAFES MNIST 99.9%+ Training")
    
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--field-channels", type=int, default=6)
    parser.add_argument("--feature-channels", type=int, default=12)
    parser.add_argument("--num-tokens", type=int, default=48)
    parser.add_argument("--llm-hidden-dim", type=int, default=192)
    parser.add_argument("--use-resonance", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-augment", action="store_true", default=True)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--save-dir", type=str, default="./checkpoints_999")
    parser.add_argument("--num-workers", type=int, default=0)
    
    return parser.parse_args()

if __name__ == "__main__":
    sys.argv = ["mnist_999"] + [
        "--epochs", "30",
        "--batch-size", "64",
        "--lr", "3e-3",
        "--weight-decay", "1e-2",
        "--field-channels", "6",
        "--feature-channels", "12",
        "--num-tokens", "48",
        "--llm-hidden-dim", "192",
        "--use-resonance",
        "--seed", "42",
        "--use-augment",
        "--label-smoothing", "0.1",
        "--save-dir", "./checkpoints_999",
    ]
    mnist_main()
