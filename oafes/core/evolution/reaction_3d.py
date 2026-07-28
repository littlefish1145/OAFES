"""
3D reaction term computation for OAFES point cloud PDE evolution.
Implements nonlinear reaction with Allen-Cahn form and gradient coupling on point clouds.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.evolution.diffusion_3d import compute_point_gradient


class ReactionOperator3D(nn.Module):
    """
    3D nonlinear reaction operator for point clouds.
    
    Computes: R_i = K_r^i(Phi_i, nabla_Phi_i, Phi_c) · |nabla_Phi_i|^1.85 · (1 - Phi_i^2)
    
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
        k_neighbors: int = 16,
    ):
        """
        Args:
            base_reaction_rate: Base reaction rate coefficient
            gradient_exponent: Power for gradient term (default 1.85)
            adaptive: Whether to use adaptive reaction rate
            color_coupling_strength: Strength of color field coupling
            k_neighbors: Number of neighbors for gradient computation
        """
        super().__init__()
        
        self.base_reaction_rate = base_reaction_rate
        self.gradient_exponent = gradient_exponent
        self.color_coupling_strength = color_coupling_strength
        self.adaptive = adaptive
        self.k = k_neighbors
        
        if adaptive:
            self.rate_network = nn.Sequential(
                nn.Linear(2, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
                nn.Softplus(),
            )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def allen_cahn_nonlinearity(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute Allen-Cahn nonlinearity: (1 - phi^2).
        
        Args:
            field: Input field [B, C, N]
            
        Returns:
            Nonlinearity [B, C, N]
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
            field: Input field [B, C, N]
            gradient_mag: Gradient magnitude [B, C, N]
            color_field: Optional color field for coupling
            
        Returns:
            Reaction rate [B, C, N]
        """
        B, C, N = field.shape
        
        if self.adaptive:
            combined = torch.cat([
                field.mean(dim=1, keepdim=True).transpose(1, 2),  # [B, N, 1]
                gradient_mag.mean(dim=1, keepdim=True).transpose(1, 2),  # [B, N, 1]
            ], dim=-1)  # [B, N, 2]
            rate = self.rate_network(combined)  # [B, N, 1]
            rate = rate.transpose(1, 2)  # [B, 1, N]
        else:
            rate = torch.full((B, 1, N), self.base_reaction_rate, device=field.device)
            
        if color_field is not None:
            color_influence = torch.sigmoid(color_field.mean(dim=1, keepdim=True))
            rate = rate * (1.0 + self.color_coupling_strength * color_influence)
            
        return rate.expand_as(field)

    def forward(
        self,
        field: torch.Tensor,
        points: torch.Tensor,
        color_field: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute reaction term R_i on point cloud.
        
        Args:
            field: Input field [B, C, N]
            points: Point coordinates [B, N, 3]
            color_field: Optional color field for coupling
            
        Returns:
            Reaction term [B, C, N]
        """
        gradient_mag = compute_point_gradient(field, points, self.k)
        rate = self.compute_reaction_rate(field, gradient_mag, color_field)
        nonlinearity = self.allen_cahn_nonlinearity(field)
        
        gradient_term = gradient_mag ** self.gradient_exponent
        
        return rate * gradient_term * nonlinearity


class CoupledReaction3D(nn.Module):
    """Multi-field coupled reaction operator for point clouds."""

    def __init__(
        self,
        num_fields: int = 4,
        base_reaction_rate: float = 0.5,
        gradient_exponent: float = 1.85,
        k_neighbors: int = 16,
    ):
        """
        Args:
            num_fields: Number of fields to couple
            base_reaction_rate: Base reaction rate
            gradient_exponent: Power for gradient term
            k_neighbors: Number of neighbors
        """
        super().__init__()
        
        self.num_fields = num_fields
        
        self.operators = nn.ModuleList([
            ReactionOperator3D(
                base_reaction_rate=base_reaction_rate * (1 + 0.2 * i),
                gradient_exponent=gradient_exponent,
                adaptive=True,
                k_neighbors=k_neighbors,
            )
            for i in range(num_fields)
        ])

    def forward(
        self,
        fields: list,
        points: torch.Tensor,
    ) -> list:
        """
        Compute coupled reaction for all fields.
        
        Args:
            fields: List of field tensors [Phi_g, Phi_c, Phi_f, Phi_p]
            points: Point coordinates [B, N, 3]
            
        Returns:
            List of reaction terms
        """
        reactions = []
        for i, (field, op) in enumerate(zip(fields, self.operators)):
            color_field = fields[1] if i != 1 and len(fields) > 1 else None
            reaction = op(field, points, color_field)
            reactions.append(reaction)
        return reactions
