"""
3D Color field (Phi_c) for OAFES point clouds.
Encodes color/reflectance and material information using KAN encoding.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder


class PointCloudLocalStats(nn.Module):
    """Compute local color/intensity statistics for point clouds."""

    def __init__(self, k: int = 16):
        super().__init__()
        self.k = k

    def knn_query(self, points: torch.Tensor, k: int) -> torch.Tensor:
        """KNN query."""
        dist = torch.cdist(points, points)
        _, indices = torch.topk(dist, k + 1, largest=False, dim=-1)
        return indices[:, :, 1:]

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> dict:
        """
        Compute local statistics.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features (intensity/RGB) [B, N, C]
            
        Returns:
            Dict with local_mean, local_var, local_max
        """
        B, N, C = features.shape
        k = min(self.k, N - 1)
        
        knn_idx = self.knn_query(points, k)  # [B, N, k]
        
        batch_range = torch.arange(B, device=points.device)
        neighbor_features = features[batch_range[:, None, None], knn_idx]  # [B, N, k, C]
        
        local_mean = neighbor_features.mean(dim=2)  # [B, N, C]
        local_var = (neighbor_features - local_mean.unsqueeze(2)).pow(2).mean(dim=2)  # [B, N, C]
        local_max = neighbor_features.max(dim=2)[0]  # [B, N, C]
        
        global_mean = features.mean(dim=1, keepdim=True)  # [B, 1, C]
        global_std = features.std(dim=1, keepdim=True) + 1e-8  # [B, 1, C]
        
        return {
            "local_mean": local_mean,
            "local_var": local_var,
            "local_max": local_max,
            "global_mean": global_mean.expand(-1, N, -1),
            "global_std": global_std.expand(-1, N, -1),
        }


class ColorField3D(nn.Module):
    """
    3D Color field encoder (Phi_c) for point clouds.
    
    Encodes color/reflectance information from point clouds using:
    - Raw color/intensity values
    - Local color statistics (mean, variance, max)
    - Normalized color (z-score)
    - Position encoding
    - KAN-based feature extraction
    """

    def __init__(
        self,
        in_channels: int = 3,
        field_channels: int = 16,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
        k_neighbors: int = 16,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [64, 32]
            
        self.local_stats = PointCloudLocalStats(k_neighbors)
        
        self.kan_encoder = KANFieldEncoder(
            input_dim=in_channels * 5 + 3,  # 5*color_features + 3*position
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels

    def compute_color_features(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute color features from point cloud.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C] (RGB or intensity)
            
        Returns:
            Feature tensor [B, N, 6*C + 3]
        """
        stats = self.local_stats(points, features)
        
        color_features = torch.cat([
            features,                          # Raw color
            stats["local_mean"],               # Local mean
            stats["local_var"].clamp(min=0),   # Local variance
            stats["local_max"],                # Local max
            (features - stats["global_mean"]) / stats["global_std"],  # Normalized
            points,                            # Position encoding
        ], dim=-1)
        
        return color_features

    def forward(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode point cloud to color field.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Color field [B, field_channels, N]
        """
        features_3d = self.compute_color_features(points, features)
        field = self.kan_encoder(features_3d)
        return field.transpose(1, 2)
