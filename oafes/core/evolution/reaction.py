"""
Reaction term computation for OAFES PDE evolution.
Implements nonlinear reaction with Allen-Cahn form and gradient coupling.
"""

from typing import Optional

import torch
import torch.nn as nn


def compute_gradient_central(field: torch.Tensor) -> tuple:
    """
    Compute gradient using central differences.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        (grad_x, grad_y) each [B, C, H, W]
    """
    B, C, H, W = field.shape
    
    grad_x = torch.zeros_like(field)
    grad_y = torch.zeros_like(field)
    
    padded = torch.nn.functional.pad(field, (1, 1, 1, 1), mode='replicate')
    
    grad_x = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) / 2.0
    grad_y = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) / 2.0
    
    return grad_x, grad_y


def compute_gradient_magnitude(field: torch.Tensor) -> torch.Tensor:
    """
    Compute |∇φ| gradient magnitude.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        Gradient magnitude [B, C, H, W]
    """
    grad_x, grad_y = compute_gradient_central(field)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)


class ReactionOperator(nn.Module):
    """
    Nonlinear reaction operator.
    
    Computes: R_i = K_r^i(Φ_i, ∇Φ_i, Φ_c) · |∇Φ_i|^1.85 · (1 - Φ_i^2)
    
    This implements a generalized Allen-Cahn type reaction term that:
    - Drives field values towards ±1 (double-well potential)
    - Couples with gradient magnitude for edge enhancement
    - Interacts with color field for material-dependent reactions
    """

    def __init__(
        self,
        base_reaction_rate: float = 0.5,
        gradient_exponent: float = 1.85,
        adaptive: bool = True,
        color_coupling_strength: float = 0.3,
    ):
        """
        Args:
            base_reaction_rate: Base reaction rate coefficient
            gradient_exponent: Power for gradient term (default 1.85)
            adaptive: Whether to use adaptive reaction rate
            color_coupling_strength: Strength of color field coupling
        """
        super().__init__()
        
        self.base_reaction_rate = base_reaction_rate
        self.gradient_exponent = gradient_exponent
        self.color_coupling_strength = color_coupling_strength
        self.adaptive = adaptive
        
        if adaptive:
            self.rate_network = nn.Sequential(
                nn.Conv2d(2, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 1, kernel_size=1),
                nn.Softplus(),
            )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def allen_cahn_nonlinearity(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute Allen-Cahn nonlinearity: (1 - φ^2).
        
        Args:
            field: Input field [B, C, H, W]
            
        Returns:
            Nonlinearity [B, C, H, W]
        """
        return 1.0 - field ** 2

    def compute_reaction_rate(
        self,
        field: torch.Tensor,
        gradient_mag: torch.Tensor,
        color_field: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute spatially varying reaction rate.
        
        Args:
            field: Input field [B, C, H, W]
            gradient_mag: Gradient magnitude [B, C, H, W]
            color_field: Optional color field for coupling
            
        Returns:
            Reaction rate [B, C, H, W]
        """
        if self.adaptive:
            combined = torch.cat([field.mean(dim=1, keepdim=True), gradient_mag.mean(dim=1, keepdim=True)], dim=1)
            rate = self.rate_network(combined)
        else:
            rate = torch.full_like(field[:, :1, :, :], self.base_reaction_rate)
            
        if color_field is not None:
            color_influence = torch.sigmoid(color_field.mean(dim=1, keepdim=True))
            rate = rate * (1.0 + self.color_coupling_strength * color_influence)
            
        return rate.expand_as(field)

    def forward(
        self,
        field: torch.Tensor,
        color_field: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute reaction term R_i.
        
        Args:
            field: Input field [B, C, H, W]
            color_field: Optional color field for coupling
            
        Returns:
            Reaction term [B, C, H, W]
        """
        gradient_mag = compute_gradient_magnitude(field)
        rate = self.compute_reaction_rate(field, gradient_mag, color_field)
        nonlinearity = self.allen_cahn_nonlinearity(field)
        
        gradient_term = gradient_mag ** self.gradient_exponent
        
        return rate * gradient_term * nonlinearity


class CoupledReaction(nn.Module):
    """Multi-field coupled reaction operator."""

    def __init__(
        self,
        num_fields: int = 4,
        base_reaction_rate: float = 0.5,
        gradient_exponent: float = 1.85,
    ):
        """
        Args:
            num_fields: Number of fields to couple
            base_reaction_rate: Base reaction rate
            gradient_exponent: Power for gradient term
        """
        super().__init__()
        
        self.num_fields = num_fields
        
        self.operators = nn.ModuleList([
            ReactionOperator(
                base_reaction_rate=base_reaction_rate * (1 + 0.2 * i),
                gradient_exponent=gradient_exponent,
                adaptive=True,
            )
            for i in range(num_fields)
        ])

    def forward(
        self,
        fields: list,
    ) -> list:
        """
        Compute coupled reaction for all fields.
        
        Args:
            fields: List of field tensors [Φ_g, Φ_c, Φ_f, Φ_p]
            
        Returns:
            List of reaction terms
        """
        reactions = []
        for i, (field, op) in enumerate(zip(fields, self.operators)):
            color_field = fields[1] if i != 1 and len(fields) > 1 else None
            reaction = op(field, color_field)
            reactions.append(reaction)
        return reactions
