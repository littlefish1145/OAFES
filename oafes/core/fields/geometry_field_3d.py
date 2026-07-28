"""
3D Geometry field (Phi_g) for OAFES point clouds.
Encodes spatial structure information using point cloud geometric features.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder


class PointCloudEdgeDetector(nn.Module):
    """Learnable edge detection for point clouds using local geometry."""

    def __init__(self, in_channels: int = 3, k: int = 16):
        super().__init__()
        self.k = k
        self.in_channels = in_channels
        
        # Local feature extraction
        self.local_conv = nn.Sequential(
            nn.Conv1d(in_channels * 2, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        
        # Curvature estimation
        self.curvature_net = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.kaiming_normal_(param)

    def knn_query(self, points: torch.Tensor, k: int) -> torch.Tensor:
        """
        KNN query to find k-nearest neighbors.
        
        Args:
            points: Point coordinates [B, N, 3]
            k: Number of neighbors
            
        Returns:
            Indices [B, N, k]
        """
        # Compute pairwise distances
        dist = torch.cdist(points, points)  # [B, N, N]
        
        # Get k nearest neighbors (excluding self)
        _, indices = torch.topk(dist, k + 1, largest=False, dim=-1)
        return indices[:, :, 1:]  # Remove self, [B, N, k]

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Compute edge features for point cloud.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Edge magnitude [B, N, 1]
        """
        B, N, _ = points.shape
        
        # Get KNN indices
        knn_idx = self.knn_query(points, self.k)  # [B, N, k]
        
        # Gather neighbor features
        batch_range = torch.arange(B, device=points.device)
        neighbor_features = features[batch_range[:, None, None], knn_idx]  # [B, N, k, C]
        center_features = features.unsqueeze(2).expand(-1, -1, self.k, -1)  # [B, N, k, C]
        
        # Compute local edge features
        edge_features = torch.cat([center_features, neighbor_features - center_features], dim=-1)
        edge_features = edge_features.view(B * N, self.k, -1).transpose(1, 2)  # [B*N, 2C, k]
        
        local_out = self.local_conv(edge_features)  # [B*N, 64, k]
        local_out = local_out.max(dim=-1, keepdim=True)[0]  # [B*N, 64, 1]
        local_out = local_out.view(B, N, 64).transpose(1, 2)  # [B, 64, N]
        
        # Estimate curvature (edge magnitude proxy)
        curvature = self.curvature_net(local_out)  # [B, 1, N]
        
        return curvature.transpose(1, 2)  # [B, N, 1]


class GeometryField3D(nn.Module):
    """
    3D Geometry field encoder (Phi_g) for point clouds.
    
    Encodes spatial structure from point clouds using:
    - Local geometric features (KNN-based)
    - Curvature estimation
    - Normal vector estimation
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
            
        self.edge_detector = PointCloudEdgeDetector(in_channels, k_neighbors)
        
        self.kan_encoder = KANFieldEncoder(
            input_dim=10,  # 3(coords) + 3(normals) + 1(curvature) + 3(position)
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels
        
        # Normal estimation network
        self.normal_net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 3, kernel_size=1),
        )

    def compute_geometric_features(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute geometric features from point cloud.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Feature tensor [B, N, 10]
        """
        B, N, _ = points.shape
        
        # Edge detection (curvature)
        curvature = self.edge_detector(points, features)  # [B, N, 1]
        
        # Estimate normals
        feat_trans = features.transpose(1, 2)  # [B, C, N]
        normals = self.normal_net(feat_trans)  # [B, 3, N]
        normals = normals.transpose(1, 2)  # [B, N, 3]
        normals = torch.nn.functional.normalize(normals, dim=-1)
        
        # Normalized coordinates (position encoding)
        coords = points  # [B, N, 3]
        
        # Combine all features
        geometric_features = torch.cat([
            points,          # [B, N, 3] - coordinates
            normals,         # [B, N, 3] - estimated normals
            curvature,       # [B, N, 1] - curvature/edge magnitude
            coords,          # [B, N, 3] - position encoding
        ], dim=-1)
        
        return geometric_features

    def forward(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode point cloud to geometry field.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Geometry field [B, field_channels, N]
        """
        features_3d = self.compute_geometric_features(points, features)
        field = self.kan_encoder(features_3d)  # [B, N, field_channels]
        return field.transpose(1, 2)  # [B, field_channels, N]
