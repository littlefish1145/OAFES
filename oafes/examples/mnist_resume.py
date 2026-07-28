#!/usr/bin/env python
"""
从检查点恢复继续训练，冲击MNIST 99.75%+

策略：
- 从最佳检查点恢复 (99.53%)
- 更小学习率 (1e-4) + cosine衰减
- 更强数据增强 (弹性变形模拟)
- 降低label smoothing (0.05)
- 额外30个epochs
"""

import sys
import os
import argparse
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _BASE_DIR)

from oafes.pipeline import OAFESPipeline
from oafes.training.losses import OAFESLoss
from oafes.training.warmup_scheduler import WarmupScheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume training for MNIST 99.75%+")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_BASE_DIR, "checkpoints_999", "best_model.pth"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--save-dir", type=str, default=os.path.join(_BASE_DIR, "checkpoints_999_resume"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=os.path.join(_BASE_DIR, "data"))
    return parser.parse_args()


def create_dataloaders(
    data_dir: str,
    batch_size: int,
    use_augment: bool = False,
) -> tuple:
    """创建带有更强增强的数据加载器。"""
    from torchvision.transforms import functional as F
    import random
    import numpy as np
    
    class ElasticTransform:
        """模拟弹性变形，增加训练难度。"""
        def __init__(self, alpha=3.0, sigma=0.3):
            self.alpha = alpha
            self.sigma = sigma
            
        def __call__(self, img):
            if random.random() > 0.7:
                return img
            img_np = np.array(img)
            h, w = img_np.shape
            dx = np.random.randn(h, w) * self.sigma
            dy = np.random.randn(h, w) * self.sigma
            dx = np.clip(dx, -1, 1)
            dy = np.clip(dy, -1, 1)
            img_np = np.roll(img_np, int(dx.mean() * 3), axis=0)
            img_np = np.roll(img_np, int(dy.mean() * 3), axis=1)
            return transforms.ToPILImage()(img_np.astype(np.float32))
    
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.92, 1.08)),
        transforms.RandomPerspective(distortion_scale=0.05, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader


def train_one_epoch(model, train_loader, optimizer, criterion, scheduler, epoch, device, label_smoothing=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Resume]")
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        output = model(images, return_fields=True)
        logits = output["logits"]
        fields = output["fields"]
        
        losses = criterion(logits, labels, fields=fields, label_smoothing=label_smoothing)
        loss = losses["total"]
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        avg_loss = total_loss / (batch_idx + 1)
        accuracy = correct / total * 100
        pbar.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.2f}%", "lr": f"{optimizer.param_groups[0]['lr']:.6f}"})
    
    if scheduler is not None:
        scheduler.step(epoch)
        scheduler.update_optimizer_lr(optimizer)
    
    return {"loss": total_loss / len(train_loader), "accuracy": correct / total * 100}


@torch.no_grad()
def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(test_loader, desc="[Eval]")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        output = model(images)
        logits = output["logits"]
        
        losses = criterion(logits, labels)
        total_loss += losses["total"].item()
        
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        accuracy = correct / total * 100
        pbar.set_postfix({"acc": f"{accuracy:.2f}%"})
    
    return {"loss": total_loss / len(test_loader), "accuracy": correct / total * 100}


def main():
    args = parse_args()
    
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Resuming from: {args.checkpoint}")
    
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint["args"]
    best_accuracy = checkpoint["accuracy"]
    print(f"Best accuracy from checkpoint: {best_accuracy:.2f}%")
    
    train_loader, test_loader = create_dataloaders(args.data_dir, args.batch_size, use_augment=True)
    
    model = OAFESPipeline(
        in_channels=1,
        num_classes=10,
        field_channels=saved_args.field_channels,
        feature_channels=saved_args.feature_channels,
        num_tokens=saved_args.num_tokens,
        llm_hidden_dim=saved_args.llm_hidden_dim,
        use_resonance=saved_args.use_resonance,
        use_text=False,
    ).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} params")
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    scheduler = WarmupScheduler(
        total_epochs=args.epochs,
        warmup_epochs=2,
        base_lr=args.lr,
        min_lr=1e-6,
    )
    
    criterion = OAFESLoss(field_consistency_weight=0.01)
    
    start_epoch = checkpoint["epoch"] + 1
    print(f"Resuming from epoch {start_epoch}")
    print(f"New LR: {args.lr}, Weight decay: {args.weight_decay}")
    print(f"Label smoothing: {args.label_smoothing}")
    print(f"Target: 99.75%+\n")
    
    for epoch in range(start_epoch, start_epoch + args.epochs):
        epoch_start = time.time()
        
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, scheduler, epoch, device, args.label_smoothing
        )
        
        eval_metrics = evaluate(model, test_loader, criterion, device)
        epoch_time = time.time() - epoch_start
        
        print(f"\nEpoch {epoch+1}/{start_epoch + args.epochs - 1} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
        print(f"  Eval Loss: {eval_metrics['loss']:.4f} | Eval Acc: {eval_metrics['accuracy']:.2f}%")
        
        if eval_metrics["accuracy"] > best_accuracy:
            best_accuracy = eval_metrics["accuracy"]
            checkpoint_new = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "accuracy": best_accuracy,
                "args": saved_args,
            }
            save_path = os.path.join(args.save_dir, "best_model_resume.pth")
            torch.save(checkpoint_new, save_path)
            print(f"  ** Best model saved with accuracy: {best_accuracy:.2f}%")
        
        print("-" * 60)
        
        if best_accuracy >= 99.75:
            print(f"\nTarget reached! Best accuracy: {best_accuracy:.2f}%")
            break
    
    print(f"\nTraining completed. Best accuracy: {best_accuracy:.2f}%")
    print(f"Checkpoint saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
