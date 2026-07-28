"""
Point cloud classification example with OAFES 3D.
Trains OAFES on synthetic point cloud dataset for testing.
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from oafes.core.model_3d import OAFES3D
from oafes.examples.pointcloud_dataset import get_synthetic_dataloaders


@torch.no_grad()
def evaluate(model, test_loader, device, epoch=0):
    """Evaluate model on test set."""
    model.eval()
    correct = 0
    total = 0
    
    pbar = tqdm(test_loader, desc="[Eval]")
    for points, labels in pbar:
        points = points.to(device)
        labels = labels.to(device)
        
        output = model(points)
        logits = output["logits"]
        
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({"acc": f"{correct/total*100:.2f}%"})
    
    return {"accuracy": correct / total * 100}


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, consistency_weight=0.01):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
    for points, labels in pbar:
        points = points.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        output = model(points, labels=labels)
        logits = output["logits"]
        consistency_loss = output["consistency_loss"]
        
        loss = criterion(logits, labels)
        loss = loss + consistency_weight * consistency_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        avg_loss = total_loss / (pbar.n + 1)
        accuracy = correct / total * 100
        
        pbar.set_postfix({
            "loss": f"{avg_loss:.4f}",
            "acc": f"{accuracy:.2f}%",
        })
    
    return {"loss": total_loss / len(train_loader), "accuracy": correct / total * 100}


def main():
    parser = argparse.ArgumentParser(description="OAFES 3D Point Cloud Classification")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--k-neighbors", type=int, default=16)
    parser.add_argument("--save-dir", type=str, default="./checkpoints_3d")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--consistency-weight", type=float, default=0.01)
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Create dataloaders
    print("Loading synthetic point cloud dataset...")
    train_loader, test_loader = get_synthetic_dataloaders(
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        num_points=args.num_points,
    )
    
    # Create model
    print(f"Creating OAFES3D model with {args.num_classes} classes...")
    model = OAFES3D(
        num_classes=args.num_classes,
        in_channels=3,
        k_neighbors=args.k_neighbors,
        field_consistency_weight=args.consistency_weight,
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_acc = 0.0
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Target: >90% accuracy on synthetic dataset\n")
    
    for epoch in range(args.epochs):
        start_time = time.time()
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch,
            consistency_weight=args.consistency_weight
        )
        
        # Evaluate
        eval_metrics = evaluate(model, test_loader, device, epoch=epoch)
        
        # Update learning rate
        scheduler.step()
        
        elapsed = time.time() - start_time
        
        print(f"\nEpoch {epoch+1}/{args.epochs} ({elapsed:.1f}s)")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
        print(f"  Eval Acc: {eval_metrics['accuracy']:.2f}%")
        print("-" * 60)
        
        # Save best model
        if eval_metrics['accuracy'] > best_acc:
            best_acc = eval_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': best_acc,
            }, os.path.join(args.save_dir, "best_model.pth"))
            print(f"  ** New best: {best_acc:.2f}% **")
    
    print(f"\nTraining completed!")
    print(f"Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
