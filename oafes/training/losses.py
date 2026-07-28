"""
Loss functions for OAFES training.
Implements main task loss, field consistency loss, and total loss.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FieldConsistencyLoss(nn.Module):
    """
    Field consistency regularization loss.
    Uses efficient vectorized gradient-based smoothness.
    """

    def __init__(
        self,
        lambda_smooth: float = 0.1,
    ):
        super().__init__()
        self.lambda_smooth = lambda_smooth

    def compute_gradient_smoothness(self, field: torch.Tensor) -> torch.Tensor:
        grad_y = field[:, :, 1:, :] - field[:, :, :-1, :]
        grad_x = field[:, :, :, 1:] - field[:, :, :, :-1]
        return grad_y.abs().mean() + grad_x.abs().mean()

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        smooth_loss = torch.tensor(0.0, device=next(iter(fields.values())).device)
        for name, field in fields.items():
            smooth_loss = smooth_loss + self.compute_gradient_smoothness(field)
        return self.lambda_smooth * smooth_loss


class OAFESLoss(nn.Module):
    """
    Combined loss function for OAFES training.
    L_total = L_main + 0.12 * L_field
    """

    def __init__(
        self,
        field_consistency_weight: float = 0.12,
    ):
        super().__init__()
        self.field_consistency_weight = field_consistency_weight
        self.field_consistency_loss = FieldConsistencyLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        fields: Optional[Dict[str, torch.Tensor]] = None,
        task_type: str = "classification",
        label_smoothing: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        main_loss = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
        
        field_loss = torch.tensor(0.0, device=logits.device)
        if fields is not None:
            field_loss = self.field_consistency_loss(fields)
            
        total_loss = main_loss + self.field_consistency_weight * field_loss
        
        return {
            "total": total_loss,
            "main": main_loss,
            "field": field_loss,
        }
