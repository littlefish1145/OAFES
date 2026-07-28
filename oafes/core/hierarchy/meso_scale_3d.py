"""
3D meso-scale evolution for OAFES point clouds.
Handles structural diffusion with field coupling.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.evolution.diffusion_3d import DiffusionOperator3D
from oafes.core.evolution.reaction_3d import ReactionOperator3D


class MesoEvolution3D(nn.Module):
    """
    3D meso-scale evolution module for point clouds.
    
    Characteristics:
    - Moderate diffusion coefficient (structure propagation)
    - Moderate reaction rate (balanced)
    - Increasing coupling between fields
    """

    def __init__(
        self,
        diffusion_coef: float = 0.05,
        reaction_rate: float = 0.5,
        coupling_strength: float = 0.15,
        gradient_exponent: float = 1.85,
        field_channels: dict = None,
        k_neighbors: int = 16,
    ):
        super().__init__()
        
        self.num_steps = 4
        self.dt = 0.015
        self.coupling_strength = coupling_strength
        
        self.diffusion_op = DiffusionOperator3D(
            base_diffusion_coef=diffusion_coef,
            adaptive=False,
            k_neighbors=k_neighbors,
        )
        
        self.reaction_op = ReactionOperator3D(
            base_reaction_rate=reaction_rate,
            gradient_exponent=gradient_exponent,
            adaptive=False,
            color_coupling_strength=0.2,
            k_neighbors=k_neighbors,
        )
        
        if field_channels is None:
            field_channels = {"geometry": 16, "color": 16, "feature": 32, "potential": 16}
        self.field_channels = field_channels
        
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _compute_coupling(self, field_i: torch.Tensor, field_j: torch.Tensor) -> torch.Tensor:
        """Compute coupling that works with any channel sizes."""
        if field_i.shape == field_j.shape:
            similarity = torch.exp(-((field_i - field_j) ** 2).mean(dim=1, keepdim=True) / 0.25)
            return self.coupling_strength * similarity * field_i
        
        target_c = field_i.shape[1]
        
        mean_j = field_j.mean(dim=1, keepdim=True)
        field_j_matched = mean_j.expand(-1, target_c, -1)
            
        similarity = torch.exp(-((field_i - field_j_matched) ** 2).mean(dim=1, keepdim=True) / 0.25)
        return self.coupling_strength * similarity * field_i

    def compute_rhs(
        self,
        fields: Dict[str, torch.Tensor],
        points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        rhs = {}
        field_list = list(fields.values())
        field_names = list(fields.keys())
        
        for i, name in enumerate(field_list):
            diffusion = self.diffusion_op(field_list[i], points)
            color_field = field_list[1] if i != 1 and len(field_list) > 1 else None
            reaction = self.reaction_op(field_list[i], points, color_field)
            
            coupling = torch.zeros_like(field_list[i])
            for j, other_name in enumerate(field_names):
                if i != j:
                    c = self._compute_coupling(field_list[i], field_list[j])
                    coupling = coupling + c * 0.05
            
            rhs[field_names[i]] = diffusion + reaction + coupling
            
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
