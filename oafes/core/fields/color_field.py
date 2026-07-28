"""
Color field (Phi_c) for OAFES.
Encodes color and material information using KAN encoding.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder
from oafes.utils.discretization import create_normalized_coords


class ColorField(nn.Module):
    """
    Color field encoder (Phi_c).
    
    Encodes color/material information from input images using:
    - Raw color values (normalized)
    - Color statistics (mean, variance)
    - Position encoding
    - KAN-based feature extraction
    
    For grayscale images (MNIST), uses intensity as color proxy.
    """

    def __init__(
        self,
        in_channels: int = 1,
        field_channels: int = 8,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
    ):
        """
        Args:
            in_channels: Input image channels
            field_channels: Output field channels
            kan_hidden_dims: KAN hidden layer dimensions
            grid_size: KAN grid size
            
        """
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [32, 16]
            
        self.kan_encoder = KANFieldEncoder(
            input_dim=5 + in_channels,
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels
        
        self.local_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize KAN encoder weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def compute_color_features(
        self,
        image: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute color features from input image.
        
        Args:
            image: Input image [B, C, H, W]
            coords: Optional precomputed coordinates [B, 2, H, W]
            
        Returns:
            Feature tensor [B, H, W, 5+C]
        """
        B, C, H, W = image.shape
        device = image.device
        
        local_mean = self.local_pool(image)
        local_max = self.max_pool(image)
        local_var = self.local_pool(image ** 2) - local_mean ** 2
        
        global_mean = image.mean(dim=(2, 3), keepdim=True).expand(-1, -1, H, W)
        global_std = image.std(dim=(2, 3), keepdim=True).expand(-1, -1, H, W) + 1e-8
        
        if coords is None:
            coords = create_normalized_coords(B, H, W, device=device)
        
        features = torch.cat([
            image,
            local_mean,
            local_var.clamp(min=0),
            local_max,
            (image - global_mean) / global_std,
            coords[:, :1, :, :],
        ], dim=1).permute(0, 2, 3, 1)
        
        return features

    def forward(
        self,
        image: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode image to color field.
        
        Args:
            image: Input image [B, C, H, W]
            coords: Optional coordinates [B, 2, H, W]
            
        Returns:
            Color field Phi_c [B, field_channels, H, W]
        """
        features = self.compute_color_features(image, coords)
        field = self.kan_encoder(features)
        return field
