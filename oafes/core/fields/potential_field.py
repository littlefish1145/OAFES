"""
Potential field (Phi_p) for OAFES.
Encodes external guidance information (text prompts, conditions) as a potential field.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder
from oafes.utils.discretization import create_normalized_coords


class PotentialField(nn.Module):
    """Potential field encoder (Phi_p)."""

    def __init__(
        self,
        text_embed_dim: int = 512,
        field_channels: int = 8,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
        noise_std: float = 0.02,
        use_text: bool = True,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [64, 32]
            
        self.use_text = use_text
        self.noise_std = noise_std
        self.text_embed_dim = text_embed_dim
        
        if use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(text_embed_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, 16),
            )
            input_dim = 16 + 2
        else:
            input_dim = 2
            
        self.kan_encoder = KANFieldEncoder(
            input_dim=input_dim,
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        
        self.spatial_modulation = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, field_channels, kernel_size=1),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        batch_size: int,
        height: int,
        width: int,
        text_embed: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        coords = create_normalized_coords(batch_size, height, width, device=device)
        
        noise = torch.randn(batch_size, 1, height, width, device=device) * self.noise_std
        
        if self.use_text and text_embed is not None:
            text_features = self.text_proj(text_embed)
            B = text_features.shape[0]
            text_spatial = text_features.view(B, -1, 1, 1).expand(-1, -1, height, width)
            text_spatial = torch.nn.functional.interpolate(
                text_spatial, size=(height, width), mode='bilinear', align_corners=True
            )
            text_spatial = text_spatial.permute(0, 2, 3, 1)
            
            spatial_coords = coords.permute(0, 2, 3, 1)
            features = torch.cat([text_spatial, spatial_coords], dim=-1)
        else:
            spatial_coords = coords.permute(0, 2, 3, 1)
            features = spatial_coords
        
        field = self.kan_encoder(features)
        field = field + noise.expand(-1, self.field_channels, -1, -1)
        
        return field

    def update_with_text(
        self,
        field: torch.Tensor,
        text_embed: torch.Tensor,
        strength: float = 0.1,
    ) -> torch.Tensor:
        if not self.use_text:
            return field
            
        B, C, H, W = field.shape
        text_features = self.text_proj(text_embed)
        text_spatial = text_features.view(B, -1, 1, 1).expand(-1, -1, H, W)
        text_spatial = torch.nn.functional.interpolate(
            text_spatial, size=(H, W), mode='bilinear', align_corners=True
        )
        
        update = self.spatial_modulation(text_spatial[:, :2, :, :]) * strength
        
        return field + update
