"""
Geometry field (Phi_g) for OAFES.
Encodes spatial structure information using edge detection and KAN encoding.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder
from oafes.utils.discretization import create_normalized_coords


class EdgeDetector(nn.Module):
    """Learnable edge detection module."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        
        self.sobel_x = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1,
            bias=False, groups=in_channels
        )
        self.sobel_y = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1,
            bias=False, groups=in_channels
        )
        
        sobel_x_kernel = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y_kernel = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        self.sobel_x.weight.data = sobel_x_kernel.expand(in_channels, -1, -1, -1)
        self.sobel_y.weight.data = sobel_y_kernel.expand(in_channels, -1, -1, -1)
        
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            grad_x = self.sobel_x(x)
            grad_y = self.sobel_y(x)
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)


class GeometryField(nn.Module):
    """
    Geometry field encoder (Phi_g).
    
    Encodes spatial structure from input images using:
    - Edge detection (Sobel filters)
    - Gradient magnitude and direction
    - Position encoding
    - KAN-based feature extraction
    """

    def __init__(
        self,
        in_channels: int = 1,
        field_channels: int = 8,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [32, 16]
            
        self.edge_detector = EdgeDetector(in_channels)
        
        self.kan_encoder = KANFieldEncoder(
            input_dim=6,
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels

    def compute_geometric_features(
        self,
        image: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, H, W = image.shape
        device = image.device
        
        edge_magnitude = self.edge_detector(image)
        
        grad_y = torch.zeros_like(image[:, :1, :, :])
        grad_x = torch.zeros_like(image[:, :1, :, :])
        grad_y[:, :, 1:-1, :] = (image[:, :1, 2:, :] - image[:, :1, :-2, :]) / 2.0
        grad_x[:, :, :, 1:-1] = (image[:, :1, :, 2:] - image[:, :1, :, :-2]) / 2.0
        
        laplacian = torch.zeros_like(image[:, :1, :, :])
        laplacian[:, :, 1:-1, 1:-1] = (
            image[:, :1, 2:, 1:-1] + 
            image[:, :1, :-2, 1:-1] + 
            image[:, :1, 1:-1, 2:] + 
            image[:, :1, 1:-1, :-2] - 
            4 * image[:, :1, 1:-1, 1:-1]
        )
        
        if coords is None:
            coords = create_normalized_coords(B, H, W, device=device)
        
        features = torch.cat([
            image.mean(dim=1, keepdim=True),
            edge_magnitude.mean(dim=1, keepdim=True),
            grad_y,
            grad_x,
            laplacian,
            coords[:, :1, :, :],
        ], dim=1).permute(0, 2, 3, 1)
        
        return features

    def forward(
        self,
        image: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = self.compute_geometric_features(image, coords)
        field = self.kan_encoder(features)
        return field
