"""
3D Feature field (Phi_f) for OAFES point clouds.
Encodes advanced geometric and semantic features using KAN encoding.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder


class PointCloudFeatureExtractor(nn.Module):
    """Multi-scale feature extraction for point clouds."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 32, k: int = 16):
        super().__init__()
        self.k = k
        self.in_channels = in_channels
        
        # Local feature extraction (similar to PointNet++)
        self.local_conv1 = nn.Sequential(
            nn.Conv1d(in_channels + 3, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        
        self.local_conv2 = nn.Sequential(
            nn.Conv1d(32 + 3, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, feature_dim, kernel_size=1),
            nn.BatchNorm1d(feature_dim),
            nn.SiLU(),
        )
        
        # Global feature
        self.global_conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=1),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, feature_dim, kernel_size=1),
            nn.BatchNorm1d(feature_dim),
            nn.SiLU(),
        )
        
        # Attention for multi-scale fusion
        self.attention = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.SiLU(),
            nn.Linear(feature_dim, 2),
            nn.Softmax(dim=-1),
        )
        
        self._init_weights()

    def knn_query(self, points: torch.Tensor, k: int) -> torch.Tensor:
        """KNN query."""
        dist = torch.cdist(points, points)
        _, indices = torch.topk(dist, k + 1, largest=False, dim=-1)
        return indices[:, :, 1:]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Extract multi-scale features from point cloud.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Features [B, N, feature_dim]
        """
        B, N, _ = points.shape
        
        # Local features with KNN
        k = min(self.k, N - 1)
        knn_idx = self.knn_query(points, k)  # [B, N, k]
        
        batch_range = torch.arange(B, device=points.device)
        neighbor_points = points[batch_range[:, None, None], knn_idx]  # [B, N, k, 3]
        center_points = points.unsqueeze(2).expand(-1, -1, k, -1)  # [B, N, k, 3]
        
        # Relative positions
        rel_pos = neighbor_points - center_points  # [B, N, k, 3]
        
        # Concatenate features with relative positions
        feat_trans = features.transpose(1, 2)  # [B, C, N]
        feat_exp = features.unsqueeze(2).expand(-1, -1, k, -1)  # [B, N, k, C]
        feat_with_pos = torch.cat([feat_exp, rel_pos], dim=-1)  # [B, N, k, C+3]
        feat_with_pos = feat_with_pos.view(B * N, k, -1).transpose(1, 2)  # [B*N, C+3, k]
        
        # Local feature extraction
        local_feat = self.local_conv1(feat_with_pos)  # [B*N, 32, k]
        local_feat = local_feat.max(dim=-1, keepdim=True)[0]  # [B*N, 32, 1]
        local_feat = local_feat.view(B, N, 32).transpose(1, 2)  # [B, 32, N]
        
        # Second level with position
        pos_exp = points.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, N)  # [B, 3, N, N]
        # Simplified: just use local features directly
        combined = torch.cat([local_feat, points.transpose(1, 2)], dim=1)  # [B, 32+3, N]
        local_feat2 = self.local_conv2(combined)  # [B, feature_dim, N]
        
        # Global features
        global_feat = self.global_conv(feat_trans)  # [B, feature_dim, N]
        global_feat = global_feat.max(dim=-1, keepdim=True)[0].expand(-1, -1, N)  # [B, feature_dim, N]
        
        # Attention-based fusion
        local_feat2 = local_feat2.transpose(1, 2)  # [B, N, feature_dim]
        global_feat = global_feat.transpose(1, 2)  # [B, N, feature_dim]
        
        combined_for_attn = torch.cat([local_feat2, global_feat], dim=-1)
        attn_weights = self.attention(combined_for_attn)  # [B, N, 2]
        
        fused = attn_weights[:, :, 0:1] * local_feat2 + attn_weights[:, :, 1:2] * global_feat
        
        return fused


class FeatureField3D(nn.Module):
    """
    3D Feature field encoder (Phi_f) for point clouds.
    
    Encodes advanced features from point clouds using:
    - Multi-scale local features (KNN-based)
    - Global context features
    - Attention-based fusion
    - Position encoding
    - KAN-based feature extraction
    """

    def __init__(
        self,
        in_channels: int = 3,
        field_channels: int = 32,
        feature_dim: int = 32,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
        k_neighbors: int = 16,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [64, 32]
        
        self.feature_extractor = PointCloudFeatureExtractor(
            in_channels, feature_dim, k_neighbors
        )
        
        input_dim = feature_dim + 3  # features + position
        self.kan_encoder = KANFieldEncoder(
            input_dim=input_dim,
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        self.in_channels = in_channels

    def forward(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode point cloud to feature field.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            
        Returns:
            Feature field [B, field_channels, N]
        """
        conv_features = self.feature_extractor(points, features)  # [B, N, feature_dim]
        
        # Add position encoding
        features_combined = torch.cat([
            conv_features,
            points,
        ], dim=-1)
        
        field = self.kan_encoder(features_combined)
        return field.transpose(1, 2)
