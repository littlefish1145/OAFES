"""
3D micro-scale evolution for OAFES point clouds.
Handles local reaction dominant, high-frequency detail preservation.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.evolution.diffusion_3d import DiffusionOperator3D
from oafes.core.evolution.reaction_3d import ReactionOperator3D


class MicroEvolution3D(nn.Module):
    """
    3D micro-scale evolution module for point clouds.
    
    Characteristics:
    - Low diffusion coefficient (preserve details)
    - High reaction rate (enhance edges)
    - Weak/no coupling (independent field evolution)
    """

    def __init__(
        self,
        diffusion_coef: float = 0.02,
        reaction_rate: float = 0.8,
        gradient_exponent: float = 1.85,
        k_neighbors: int = 16,
    ):
        super().__init__()
        
        self.num_steps = 6
        self.dt = 0.01
        
        self.diffusion_op = DiffusionOperator3D(
            base_diffusion_coef=diffusion_coef,
            adaptive=False,
            k_neighbors=k_neighbors,
        )
        
        self.reaction_op = ReactionOperator3D(
            base_reaction_rate=reaction_rate,
            gradient_exponent=gradient_exponent,
            adaptive=False,
            color_coupling_strength=0.1,
            k_neighbors=k_neighbors,
        )
        
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def compute_rhs(
        self,
        fields: Dict[str, torch.Tensor],
        points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute RHS of PDE for micro-scale.
        
        Args:
            fields: Dict of field tensors [B, C, N]
            points: Point coordinates [B, N, 3]
            
        Returns:
            Dict of RHS tensors
        """
        rhs = {}
        field_list = list(fields.values())
        field_names = list(fields.keys())
        
        for i, name in enumerate(field_names):
            diffusion = self.diffusion_op(field_list[i], points)
            color_field = field_list[1] if i != 1 and len(field_list) > 1 else None
            reaction = self.reaction_op(field_list[i], points, color_field)
            rhs[name] = diffusion + reaction
            
        return rhs

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
        points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        current_fields = {name: f.clone() for name, f in fields.items()}
        
        for step in range(self.num_steps):
            rhs = self.compute_rhs(current_fields, points)
            
            for name in current_fields:
                current_fields[name] = current_fields[name] + self.dt * rhs[name]
                current_fields[name] = torch.clamp(current_fields[name], -10.0, 10.0)
                
        return current_fields
