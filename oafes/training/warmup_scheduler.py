"""
Warmup scheduler for OAFES training.
Implements progressive field unlocking and learning rate scheduling.
"""

from typing import List, Optional

import torch
from torch.optim import Optimizer


class WarmupScheduler:
    """
    Warmup scheduler with progressive field unlocking.
    
    Gradually unlocks field components during training:
    - Phase 1 (epochs 0-2): Only geometry field
    - Phase 2 (epochs 2-4): + color field
    - Phase 3 (epochs 4-6): + feature field
    - Phase 4 (epochs 6+): Full four-field evolution
    """

    def __init__(
        self,
        total_epochs: int = 10,
        warmup_epochs: int = 2,
        field_unlock_schedule: Optional[List[int]] = None,
        base_lr: float = 1e-3,
        min_lr: float = 1e-5,
    ):
        """
        Args:
            total_epochs: Total training epochs
            warmup_epochs: Learning rate warmup epochs
            field_unlock_schedule: List of epoch indices to unlock fields
            base_lr: Base learning rate
            min_lr: Minimum learning rate
        """
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        
        if field_unlock_schedule is None:
            self.field_unlock_schedule = [0, 2, 4, 6]
        else:
            self.field_unlock_schedule = field_unlock_schedule

        self.current_epoch = 0
        self.unlocked_fields = 1

    def step(self, epoch: int) -> None:
        """
        Update scheduler state for new epoch.
        
        Args:
            epoch: Current epoch number
        """
        self.current_epoch = epoch
        
        self.unlocked_fields = sum(
            1 for unlock_epoch in self.field_unlock_schedule
            if epoch >= unlock_epoch
        )
        self.unlocked_fields = max(1, self.unlocked_fields)

    def get_learning_rate(self) -> float:
        """
        Get current learning rate with warmup and cosine decay.
        
        Returns:
            Current learning rate
        """
        if self.current_epoch < self.warmup_epochs:
            return self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
        
        progress = (self.current_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        progress = min(1.0, max(0.0, progress))
        
        cosine_decay = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine_decay.item()

    def get_field_weights(self) -> dict:
        """
        Get current field activation weights based on unlock schedule.
        
        Returns:
            Dict mapping field name to activation weight
        """
        weights = {
            "geometry": 1.0,
            "color": 0.0,
            "feature": 0.0,
            "potential": 0.0,
        }
        
        if self.unlocked_fields >= 2:
            weights["color"] = min(1.0, (self.current_epoch - self.field_unlock_schedule[1] + 1) / 2.0)
            
        if self.unlocked_fields >= 3:
            weights["feature"] = min(1.0, (self.current_epoch - self.field_unlock_schedule[2] + 1) / 2.0)
            
        if self.unlocked_fields >= 4:
            weights["potential"] = min(1.0, (self.current_epoch - self.field_unlock_schedule[3] + 1) / 2.0)
            
        return weights

    def get_active_field_names(self) -> List[str]:
        """
        Get list of currently active field names.
        
        Returns:
            List of active field names
        """
        weights = self.get_field_weights()
        return [name for name, w in weights.items() if w > 0.0]

    def update_optimizer_lr(self, optimizer: Optimizer) -> None:
        """
        Update optimizer learning rate.
        
        Args:
            optimizer: PyTorch optimizer
        """
        lr = self.get_learning_rate()
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


class CosineAnnealingWithWarmup:
    """Standard cosine annealing with linear warmup."""

    def __init__(
        self,
        optimizer: Optimizer,
        total_epochs: int,
        warmup_epochs: int = 2,
        min_lr: float = 1e-5,
    ):
        """
        Args:
            optimizer: PyTorch optimizer
            total_epochs: Total epochs
            warmup_epochs: Warmup epochs
            min_lr: Minimum learning rate
        """
        self.optimizer = optimizer
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]["lr"]
        self.current_epoch = 0

    def step(self, epoch: int) -> None:
        """Update learning rate."""
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            progress = min(1.0, max(0.0, progress))
            cosine_decay = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)))
            lr = self.min_lr + (self.base_lr - self.min_lr) * cosine_decay.item()
            
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_last_lr(self) -> List[float]:
        """Get current learning rates."""
        return [group["lr"] for group in self.optimizer.param_groups]
