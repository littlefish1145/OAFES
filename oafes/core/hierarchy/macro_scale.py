"""
Macro-scale evolution for OAFES.
Handles steps 16-24: semantic emergence with strong text guidance.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.evolution.diffusion import DiffusionOperator
from oafes.core.evolution.reaction import ReactionOperator


class MacroEvolution(nn.Module):
    """
    Macro-scale evolution module.
    
    Characteristics:
    - Steps: 16-24 (8 steps)
    - High diffusion coefficient (global structure)
    - Low reaction rate (stabilization)
    - Strong coupling between fields (semantic integration)
    - Strong text guidance (semantic alignment)
    """

    def __init__(
        self,
        diffusion_coef: float = 0.08,
        reaction_rate: float = 0.3,
        coupling_strength: float = 0.25,
        gradient_exponent: float = 1.85,
        field_channels: dict = None,
    ):
        super().__init__()
        
        self.num_steps = 2
        self.dt = 0.02
        self.coupling_strength = coupling_strength
        
        self.diffusion_op = DiffusionOperator(
            base_diffusion_coef=diffusion_coef,
            adaptive=False,
        )
        
        self.reaction_op = ReactionOperator(
            base_reaction_rate=reaction_rate,
            gradient_exponent=gradient_exponent,
            adaptive=False,
            color_coupling_strength=0.15,
        )
        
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
        if field_i.shape == field_j.shape:
            similarity = torch.exp(-((field_i - field_j) ** 2).mean(dim=1, keepdim=True) / 0.16)
            return self.coupling_strength * similarity * field_i
        
        target_c = field_i.shape[1]
        source_c = field_j.shape[1]
        
        if source_c != target_c:
            mean_j = field_j.mean(dim=1, keepdim=True)
            field_j_matched = mean_j.expand(-1, target_c, -1, -1)
        else:
            field_j_matched = field_j
            
        similarity = torch.exp(-((field_i - field_j_matched) ** 2).mean(dim=1, keepdim=True) / 0.16)
        return self.coupling_strength * similarity * field_i

    def compute_rhs(
        self,
        fields: Dict[str, torch.Tensor],
        text_embed: Optional[torch.Tensor] = None,
        text_strength: float = 0.3,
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
                    coupling = coupling + c * 0.1
            
            text_term = torch.zeros_like(field_list[i])
            if text_embed is not None:
                text_term = text_strength * torch.ones_like(field_list[i]) * text_embed.mean()
            
            rhs[field_names[i]] = diffusion + reaction + coupling + text_term
            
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
