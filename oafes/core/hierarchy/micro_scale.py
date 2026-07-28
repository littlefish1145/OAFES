"""
Micro-scale evolution for OAFES.
Handles steps 0-6: local reaction dominant, high-frequency detail preservation.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.evolution.pde_solver import rk4_step
from oafes.core.evolution.diffusion import DiffusionOperator
from oafes.core.evolution.reaction import ReactionOperator


class MicroEvolution(nn.Module):
    """
    Micro-scale evolution module.
    
    Characteristics:
    - Steps: 0-6 (6 steps)
    - Low diffusion coefficient (preserve details)
    - High reaction rate (enhance edges)
    - Weak/no coupling (independent field evolution)
    - No text guidance (self-organization)
    """

    def __init__(
        self,
        diffusion_coef: float = 0.02,
        reaction_rate: float = 0.8,
        gradient_exponent: float = 1.85,
    ):
        """
        Args:
            diffusion_coef: Diffusion coefficient (low for detail preservation)
            reaction_rate: Reaction rate (high for edge enhancement)
            gradient_exponent: Power for gradient term
        """
        super().__init__()
        
        self.num_steps = 6
        self.dt = 0.01
        
        self.diffusion_op = DiffusionOperator(
            base_diffusion_coef=diffusion_coef,
            adaptive=False,
        )
        
        self.reaction_op = ReactionOperator(
            base_reaction_rate=reaction_rate,
            gradient_exponent=gradient_exponent,
            adaptive=False,
            color_coupling_strength=0.1,
        )
        
        self._init()

    def _init(self) -> None:
        """Initialize."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def compute_rhs(
        self,
        fields: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute RHS of PDE for micro-scale.
        
        Args:
            fields: Dict of field tensors
            
        Returns:
            Dict of RHS tensors
        """
        rhs = {}
        field_list = list(fields.values())
        field_names = list(fields.keys())
        
        for i, name in enumerate(field_names):
            diffusion = self.diffusion_op(field_list[i])
            color_field = field_list[1] if i != 1 and len(field_list) > 1 else None
            reaction = self.reaction_op(field_list[i], color_field)
            rhs[name] = diffusion + reaction
            
        return rhs

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        current_fields = {name: f.clone() for name, f in fields.items()}
        
        for step in range(self.num_steps):
            rhs = self.compute_rhs(current_fields)
            
            for name in current_fields:
                current_fields[name] = current_fields[name] + self.dt * rhs[name]
                current_fields[name] = torch.clamp(current_fields[name], -10.0, 10.0)
                
        return current_fields
