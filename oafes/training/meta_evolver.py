"""
Meta-Evolver for OAFES.
Dynamic parameter controller that adjusts evolution parameters based on field state.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class MetaEvolver(nn.Module):
    """
    Dynamic parameter controller for field evolution.
    
    Inputs: Current field states {Φ_i}, text potential Ψ_text, task type
    Outputs: α_ij (coupling strength), β (diffusion coefficient),
             Δt (step size), T_remain (remaining steps)
    
    Implementation: Small KAN + SSM, parameter size ≈ 0.5M
    """

    def __init__(
        self,
        field_channels: Dict[str, int] = None,
        hidden_dim: int = 64,
        output_dim: int = 16,
    ):
        """
        Args:
            field_channels: Dict mapping field name to channel count
            hidden_dim: Hidden state dimension
            output_dim: Output parameter dimension
        """
        super().__init__()
        
        if field_channels is None:
            field_channels = {
                "geometry": 8,
                "color": 8,
                "feature": 16,
                "potential": 8,
            }
            
        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        total_channels = sum(field_channels.values())
        
        self.encoder = nn.Sequential(
            nn.Conv2d(total_channels, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
        )
        
        self.controller = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_fields(self, fields: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Encode all fields into a single representation.
        
        Args:
            fields: Dict of field tensors
            
        Returns:
            Encoded representation [B, hidden_dim, 1, 1]
        """
        concatenated = torch.cat(list(fields.values()), dim=1)
        return self.encoder(concatenated)

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
        task_type: str = "classification",
    ) -> Dict[str, torch.Tensor]:
        """
        Compute dynamic evolution parameters.
        
        Args:
            fields: Current field states
            task_type: Task type
            
        Returns:
            Dict with dynamic parameters:
                - alpha: Coupling strengths [B, num_pairs]
                - beta: Diffusion coefficients [B, num_fields]
                - dt: Adaptive step size [B, 1]
                - gamma: Reaction rates [B, num_fields]
        """
        encoded = self.encode_fields(fields)
        encoded_flat = encoded.view(encoded.shape[0], -1)
        
        params = self.controller(encoded_flat)
        
        num_fields = len(fields)
        num_pairs = num_fields * (num_fields - 1)
        
        alpha = torch.sigmoid(params[:, :num_pairs]).view(-1, num_fields, num_fields - 1)
        beta = torch.sigmoid(params[:, num_pairs:num_pairs + num_fields]) * 0.1 + 0.01
        dt = torch.sigmoid(params[:, num_pairs + num_fields:num_pairs + num_fields + 1]) * 0.05
        gamma = torch.sigmoid(params[:, num_pairs + num_fields + 1:]) * 0.5 + 0.1
        
        return {
            "alpha": alpha,
            "beta": beta,
            "dt": dt,
            "gamma": gamma,
        }


class SimpleMetaController(nn.Module):
    """
    Simplified meta controller for MNIST and simple tasks.
    
    Uses fixed parameters with learnable scaling factors.
    """

    def __init__(
        self,
        num_fields: int = 4,
    ):
        """
        Args:
            num_fields: Number of fields
        """
        super().__init__()
        
        self.num_fields = num_fields
        
        self.diffusion_scale = nn.Parameter(torch.ones(num_fields) * 0.05)
        self.reaction_scale = nn.Parameter(torch.ones(num_fields) * 0.5)
        self.coupling_scale = nn.Parameter(torch.ones(num_fields, num_fields) * 0.1)
        
        with torch.no_grad():
            self.coupling_scale.fill_diagonal_(0.0)

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Get evolution parameters.
        
        Args:
            fields: Current field states
            
        Returns:
            Dict with parameters
        """
        return {
            "diffusion_coef": self.diffusion_scale.abs(),
            "reaction_rate": self.reaction_scale.abs(),
            "coupling_matrix": self.coupling_scale.abs(),
        }
