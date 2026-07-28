"""
Feature field (Phi_f) for OAFES.
Encodes advanced visual features using KAN encoding.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder
from oafes.utils.discretization import create_normalized_coords


class FeatureExtractor(nn.Module):
    """Multi-scale feature extraction module."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 16):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.Conv2d(8, feature_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim // 2),
            nn.SiLU(),
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, feature_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim // 2),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.conv1(x)
        f2 = self.conv2(x)
        return torch.cat([f1, f2], dim=1)


class FeatureField(nn.Module):
    """Feature field encoder (Phi_f)."""

    def __init__(
        self,
        in_channels: int = 1,
        field_channels: int = 16,
        feature_dim: int = 16,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [32, 16]
        
        self.feature_extractor = FeatureExtractor(in_channels, feature_dim)
        
        input_dim = feature_dim + 2
        self.kan_encoder = KANFieldEncoder(
            input_dim=input_dim,
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels
        
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        image: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, H, W = image.shape
        device = image.device
        
        conv_features = self.feature_extractor(image)
        
        if coords is None:
            coords = create_normalized_coords(B, H, W, device=device)
        
        features = torch.cat([
            conv_features,
            coords,
        ], dim=1).permute(0, 2, 3, 1)
        
        field = self.kan_encoder(features)
        return field
