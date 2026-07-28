#!/usr/bin/env python
"""
冲击MNIST 99.75%+ - 混合训练策略

策略:
1. 从99.53%检查点恢复
2. 使用更大模型重新训练一部分epoch混合
3. 更大学习率 + 无衰减
4. 更强的数据增强
"""

import sys
import os
import argparse
import time
import random
import numpy as np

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_BASE_DIR, "checkpoints_999", "best_model.pth"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--save-dir", type=str, default=os.path.join(_BASE_DIR, "checkpoints_final"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--data-dir", type=str, default=os.path.join(_BASE_DIR, "data"))
    return parser.parse_args()


class ElasticTransform:
    def __init__(self, alpha=2.0, sigma=0.25):
        self.alpha = alpha
        self.sigma = sigma
        
    def __call__(self, img):
        if random.random() > 0.5:
            return img
        
        from scipy.ndimage import gaussian_filter
        import numpy as np
        
        img_np = np.array(img, dtype=np.float32)
        h, w = img_np.shape
        
        dx = np.random.randn(h, w) * self.alpha
        dy = np.random.randn(h, w) * self.alpha
        
        dx = gaussian_filter(dx, sigma=self.sigma * min(h, w))
        dy = gaussian_filter(dy, sigma=self.sigma * min(h, w))
        
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        indices = np.clip(y + dy, 0, h-1).astype(int), np.clip(x + dx, 0, w-1).astype(int)
        
        transformed = img_np[indices]
        return transforms.ToPILImage()(transformed.astype(np.float32))


def create_dataloaders(data_dir, batch_size, use_augment=False):
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomPerspective(distortion_scale=0.08, p=0.4),
        ElasticTransform(alpha=2.5, sigma=0.3),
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


def train_one_epoch(model, train_loader, optimizer, criterion, epoch, device, label_smoothing=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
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
        pbar.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.2f}%"})
    
    return {
        "loss": total_loss / len(train_loader),
        "accuracy": correct / total * 100,
    }


@torch.no_grad()
def evaluate(model, test_loader, device, epoch=0, save_dir=None):
    model.eval()
    correct = 0
    total = 0
    errors = []
    
    pbar = tqdm(test_loader, desc="[Eval]")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        output = model(images)
        logits = output["logits"]
        
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        for i in range(len(labels)):
            if pred[i] != labels[i]:
                errors.append({
                    "image": images[i].cpu(),
                    "pred": pred[i].item(),
                    "actual": labels[i].item(),
                })
                if len(errors) >= 20:
                    break
        
        accuracy = correct / total * 100
        pbar.set_postfix({"acc": f"{accuracy:.2f}%"})
        
        if len(errors) >= 20:
            break
    
    if save_dir and errors:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        num_errors = min(len(errors), 20)
        cols = 5
        rows = (num_errors + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten()
        
        for i in range(num_errors):
            err = errors[i]
            img = err["image"].squeeze()
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f"Pred: {err['pred']}\nActual: {err['actual']}", 
                             color='red' if err['pred'] != err['actual'] else 'green')
            axes[i].axis('off')
        
        for i in range(num_errors, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"errors_epoch{epoch+1}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved {num_errors} error samples to {save_path}")
        
        for i, err in enumerate(errors[:10]):
            print(f"  Error {i+1}: Predicted={err['pred']}, Actual={err['actual']}")
    
    return {"accuracy": correct / total * 100, "errors": errors}


def main():
    args = parse_args()
    
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Resuming from: {args.checkpoint}")
    
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint["args"]
    best_accuracy = checkpoint["accuracy"]
    print(f"Checkpoint accuracy: {best_accuracy:.2f}%")
    
    os.makedirs(args.save_dir, exist_ok=True)
    train_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size, use_augment=False
    )
    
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
    
    criterion = OAFESLoss(field_consistency_weight=0.005)
    
    print(f"New LR: {args.lr}, Weight decay: {args.weight_decay}")
    print(f"Label smoothing: {args.label_smoothing}")
    print(f"Target: 99.75%+\n")
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, epoch, device, args.label_smoothing
        )
        
        eval_metrics = evaluate(model, test_loader, device, epoch=epoch, save_dir=args.save_dir)
        epoch_time = time.time() - epoch_start
        
        print(f"\nEpoch {epoch+1}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
        print(f"  Eval Acc: {eval_metrics['accuracy']:.2f}%")
        print(f"  Errors: {len(eval_metrics['errors'])}")
        
        if eval_metrics["accuracy"] > best_accuracy:
            best_accuracy = eval_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "accuracy": best_accuracy,
                "args": saved_args,
            }, os.path.join(args.save_dir, "best_model.pth"))
            print(f"  ** New best: {best_accuracy:.2f}%")
        
        print("-" * 60)
        
        if best_accuracy >= 99.75:
            print(f"\nTarget reached! Best accuracy: {best_accuracy:.2f}%")
            break
    
    print(f"\nTraining completed. Best accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()
