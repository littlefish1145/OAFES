"""
Meso-scale evolution for OAFES.
Handles steps 6-16: structural diffusion with weak text guidance.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.evolution.diffusion import DiffusionOperator
from oafes.core.evolution.reaction import ReactionOperator


class MesoEvolution(nn.Module):
    """
    Meso-scale evolution module.
    
    Characteristics:
    - Steps: 6-16 (10 steps)
    - Moderate diffusion coefficient (structure propagation)
    - Moderate reaction rate (balanced)
    - Increasing coupling between fields
    - Weak text guidance (if available)
    """

    def __init__(
        self,
        diffusion_coef: float = 0.05,
        reaction_rate: float = 0.5,
        coupling_strength: float = 0.15,
        gradient_exponent: float = 1.85,
        field_channels: dict = None,
    ):
        super().__init__()
        
        self.num_steps = 4
        self.dt = 0.015
        self.coupling_strength = coupling_strength
        
        self.diffusion_op = DiffusionOperator(
            base_diffusion_coef=diffusion_coef,
            adaptive=False,
        )
        
        self.reaction_op = ReactionOperator(
            base_reaction_rate=reaction_rate,
            gradient_exponent=gradient_exponent,
            adaptive=False,
            color_coupling_strength=0.2,
        )
        
        self.coupling_projections = nn.ModuleDict()
        if field_channels is None:
            field_channels = {"geometry": 8, "color": 8, "feature": 16, "potential": 8}
        self.field_channels = field_channels
        
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _compute_coupling(self, field_i: torch.Tensor, field_j: torch.Tensor) -> torch.Tensor:
        """Compute coupling that works with any channel sizes."""
        if field_i.shape == field_j.shape:
            similarity = torch.exp(-((field_i - field_j) ** 2).mean(dim=1, keepdim=True) / 0.25)
            return self.coupling_strength * similarity * field_i
        
        target_c = field_i.shape[1]
        source_c = field_j.shape[1]
        
        if source_c != target_c:
            mean_j = field_j.mean(dim=1, keepdim=True)
            field_j_matched = mean_j.expand(-1, target_c, -1, -1)
        else:
            field_j_matched = field_j
            
        similarity = torch.exp(-((field_i - field_j_matched) ** 2).mean(dim=1, keepdim=True) / 0.25)
        return self.coupling_strength * similarity * field_i

    def compute_rhs(
        self,
        fields: Dict[str, torch.Tensor],
        text_embed: Optional[torch.Tensor] = None,
        text_strength: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        rhs = {}
        field_list = list(fields.values())
        field_names = list(fields.keys())
        
        for i, name in enumerate(field_list):
            diffusion = self.diffusion_op(field_list[i])
            color_field = field_list[1] if i != 1 and len(field_list) > 1 else None
            reaction = self.reaction_op(field_list[i], color_field)
            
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
        text_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        current_fields = {name: f.clone() for name, f in fields.items()}
        
        for step in range(self.num_steps):
            rhs = self.compute_rhs(current_fields, text_embed)
            
            for name in current_fields:
                current_fields[name] = current_fields[name] + self.dt * rhs[name]
                current_fields[name] = torch.clamp(current_fields[name], -10.0, 10.0)
                
        return current_fields
