"""
Cross-modal field resonator for OAFES.
Implements bidirectional resonance between visual and text fields.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class FieldResonator(nn.Module):
    """
    Cross-modal field resonator.
    """

    def __init__(
        self,
        feature_channels: int = 16,
        potential_channels: int = 8,
        resonance_strength: float = 0.1,
        sigma: float = 0.5,
    ):
        super().__init__()
        
        self.resonance_strength = resonance_strength
        self.sigma = sigma
        
        self.proj_feature = nn.Linear(feature_channels, potential_channels)
        self.proj_potential = nn.Linear(potential_channels, feature_channels)
        
        self.resonance_mlp = nn.Sequential(
            nn.Linear(feature_channels + feature_channels, 32),
            nn.SiLU(),
            nn.Linear(32, feature_channels),
        )
        
        self.inverse_resonance_mlp = nn.Sequential(
            nn.Linear(potential_channels + potential_channels, 32),
            nn.SiLU(),
            nn.Linear(32, potential_channels),
        )

    def compute_similarity(self, feature_field: torch.Tensor, potential_field: torch.Tensor) -> torch.Tensor:
        B, C_f, H, W = feature_field.shape
        C_p = potential_field.shape[1]
        
        if H != potential_field.shape[2] or W != potential_field.shape[3]:
            potential_field = torch.nn.functional.interpolate(
                potential_field, size=(H, W), mode='bilinear', align_corners=True
            )
        
        if C_p != C_f:
            potential_proj = self.proj_potential(potential_field.permute(0, 2, 3, 1))
            potential_proj = potential_proj.permute(0, 3, 1, 2)
        else:
            potential_proj = potential_field
            
        diff = feature_field - potential_proj
        sq_diff = (diff ** 2).mean(dim=1, keepdim=True)
        
        return torch.exp(-sq_diff / (self.sigma ** 2))

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
        text_embed: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        if "feature" not in fields or "potential" not in fields:
            return fields
            
        feature_field = fields["feature"]
        potential_field = fields["potential"]
        
        B, C_f, H, W = feature_field.shape
        
        similarity = self.compute_similarity(feature_field, potential_field)
        
        feature_flat = feature_field.permute(0, 2, 3, 1).reshape(B, H * W, C_f)
        potential_flat = potential_field.permute(0, 2, 3, 1).reshape(B, H * W, -1)
        
        C_p = potential_flat.shape[-1]
        if C_p != C_f:
            potential_flat = self.proj_potential(potential_flat)
            
        combined = torch.cat([feature_flat, potential_flat], dim=-1)
        R = self.resonance_mlp(combined)
        R = R.reshape(B, H, W, C_f).permute(0, 3, 1, 2)
        
        updated_feature = feature_field + self.resonance_strength * R * similarity
        
        combined_inv = torch.cat([potential_flat, feature_flat], dim=-1)
        R_inv = self.inverse_resonance_mlp(combined_inv)
        R_inv = R_inv.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        
        updated_potential = potential_field + self.resonance_strength * alpha * R_inv * similarity
        
        updated_fields = fields.copy()
        updated_fields["feature"] = updated_feature
        updated_fields["potential"] = updated_potential
        
        return updated_fields


class SelfResonator(nn.Module):
    """
    Simplified self-resonator for tasks without text (e.g., MNIST).
    """

    def __init__(
        self,
        feature_channels: int = 16,
        resonance_strength: float = 0.05,
    ):
        super().__init__()
        
        self.resonance_strength = resonance_strength
        
        self.resonance_mlp = nn.Sequential(
            nn.Linear(feature_channels * 2, 32),
            nn.SiLU(),
            nn.Linear(32, feature_channels),
        )

    def forward(
        self,
        fields: Dict[str, torch.Tensor],
        text_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if "feature" not in fields:
            return fields
            
        feature_field = fields["feature"]
        B, C, H, W = feature_field.shape
        
        similarity = torch.ones(B, 1, H, W, device=feature_field.device)
        
        feature_flat = feature_field.permute(0, 2, 3, 1).reshape(B, H * W, C)
        combined = torch.cat([feature_flat, feature_flat], dim=-1)
        
        R = self.resonance_mlp(combined)
        R = R.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        updated_feature = feature_field + self.resonance_strength * R * similarity
        
        updated_fields = fields.copy()
        updated_fields["feature"] = updated_feature
        
        return updated_fields
