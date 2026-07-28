"""
MNIST example for OAFES.
Complete training script demonstrating OAFES on MNIST digit classification.

Usage:
    python -m oafes.examples.mnist_example --epochs 10 --batch-size 64 --lr 0.001
"""

import argparse
import os
import sys
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Add parent directory to path
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _BASE_DIR)

from oafes.pipeline import OAFESPipeline
from oafes.training.losses import OAFESLoss
from oafes.training.warmup_scheduler import WarmupScheduler


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="OAFES MNIST Training")
    
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of data workers")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--data-dir", type=str, default=os.path.join(_BASE_DIR, "data"), help="Data directory")
    parser.add_argument("--save-dir", type=str, default=os.path.join(_BASE_DIR, "checkpoints"), help="Checkpoint directory")
    parser.add_argument("--field-channels", type=int, default=6, help="Field channels")
    parser.add_argument("--feature-channels", type=int, default=12, help="Feature channels")
    parser.add_argument("--num-tokens", type=int, default=48, help="Number of tokens")
    parser.add_argument("--llm-hidden-dim", type=int, default=192, help="LLM hidden dimension")
    parser.add_argument("--use-resonance", action="store_true", default=True, help="Use resonance")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use-augment", action="store_true", default=True, help="Use data augmentation")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing")
    
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_dataloaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    use_augment: bool = False,
) -> tuple:
    if use_augment:
        transform = transforms.Compose([
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
    
    train_dataset = datasets.MNIST(
        data_dir, train=True, download=True, transform=transform
    )
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(
        data_dir, train=False, download=True, transform=test_transform
    )
    
    import platform
    if platform.system() == "Windows":
        num_workers = 0
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    
    return train_loader, test_loader


def train_one_epoch(
    model: OAFESPipeline,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: OAFESLoss,
    scheduler: Optional[WarmupScheduler],
    epoch: int,
    device: torch.device,
    label_smoothing: float = 0.0,
) -> Dict[str, float]:
    model.train()
    
    total_loss = 0.0
    main_loss_sum = 0.0
    field_loss_sum = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    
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
        main_loss_sum += losses["main"].item()
        field_loss_sum += losses["field"].item()
        
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        avg_loss = total_loss / (batch_idx + 1)
        accuracy = correct / total * 100
        
        pbar.set_postfix({
            "loss": f"{avg_loss:.4f}",
            "acc": f"{accuracy:.2f}%",
            "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
        })
        
    if scheduler is not None:
        scheduler.step(epoch)
        scheduler.update_optimizer_lr(optimizer)
        
    return {
        "loss": total_loss / len(train_loader),
        "main_loss": main_loss_sum / len(train_loader),
        "field_loss": field_loss_sum / len(train_loader),
        "accuracy": correct / total * 100,
    }


@torch.no_grad()
def evaluate(
    model: OAFESPipeline,
    test_loader: DataLoader,
    criterion: OAFESLoss,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model on test set.
    
    Args:
        model: OAFES model
        test_loader: Test dataloader
        criterion: Loss function
        device: Device
        
    Returns:
        Dict with evaluation metrics
    """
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
        
    return {
        "loss": total_loss / len(test_loader),
        "accuracy": correct / total * 100,
    }


def visualize_field_evolution(
    model: OAFESPipeline,
    image: torch.Tensor,
    save_path: str,
    device: torch.device,
) -> None:
    """
    Visualize field evolution for a single image.
    
    Args:
        model: OAFES model
        image: Single image tensor
        save_path: Path to save visualization
        device: Device
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        model.eval()
        image = image.unsqueeze(0).to(device)
        
        with torch.no_grad():
            fields = model.initialize_fields(image)
        
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        field_names = ["geometry", "color", "feature", "potential"]
        
        for i, name in enumerate(field_names):
            field = fields[name][0]
            avg_field = field.mean(dim=0).cpu().numpy()
            
            im = axes[i].imshow(avg_field, cmap="viridis")
            axes[i].set_title(f"{name.capitalize()} Field")
            axes[i].axis("off")
            plt.colorbar(im, ax=axes[i], fraction=0.046)
            
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        
        print(f"Field visualization saved to {save_path}")
    except ImportError:
        print("matplotlib not available, skipping visualization")


def main():
    """Main training function."""
    args = parse_args()
    
    set_seed(args.seed)
    
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        
    print(f"Using device: {device}")
    print(f"Training OAFES on MNIST for {args.epochs} epochs")
    print(f"Batch size: {args.batch_size}, LR: {args.lr}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    train_loader, test_loader = create_dataloaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.use_augment,
    )
    
    model = OAFESPipeline(
        in_channels=1,
        num_classes=10,
        field_channels=args.field_channels,
        feature_channels=args.feature_channels,
        num_tokens=args.num_tokens,
        llm_hidden_dim=args.llm_hidden_dim,
        use_resonance=args.use_resonance,
        use_text=False,
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    
    scheduler = WarmupScheduler(
        total_epochs=args.epochs,
        warmup_epochs=3,
        base_lr=args.lr,
        min_lr=1e-5,
    )
    
    criterion = OAFESLoss(
        field_consistency_weight=0.02,
    )
    
    best_accuracy = 0.0
    training_start = time.time()
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, scheduler, epoch, device, args.label_smoothing
        )
        
        eval_metrics = evaluate(model, test_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        
        print(f"\nEpoch {epoch+1}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
        print(f"  Eval Loss: {eval_metrics['loss']:.4f} | Eval Acc: {eval_metrics['accuracy']:.2f}%")
        
        if eval_metrics["accuracy"] > best_accuracy:
            best_accuracy = eval_metrics["accuracy"]
            
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "accuracy": best_accuracy,
                "args": args,
            }
            
            save_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save(checkpoint, save_path)
            print(f"  ** Best model saved with accuracy: {best_accuracy:.2f}%")
            
        print("-" * 60)
        
    training_time = time.time() - training_start
    print(f"\nTraining completed in {training_time:.1f}s")
    print(f"Best test accuracy: {best_accuracy:.2f}%")
    
    model.eval()
    test_images, test_labels = next(iter(test_loader))
    sample_image = test_images[0]
    
    viz_path = os.path.join(args.save_dir, "field_evolution.png")
    visualize_field_evolution(model, sample_image, viz_path, device)
    
    with torch.no_grad():
        sample_input = sample_image.unsqueeze(0).to(device)
        output = model(sample_input)
        pred = output["logits"].argmax(dim=1).item()
        actual = test_labels[0].item()
        print(f"\nSample prediction: {pred} (actual: {actual})")
        
    print(f"\nCheckpoint saved to: {args.save_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
