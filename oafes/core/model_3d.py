"""
3D OAFES model for point cloud classification.
Combines four-field evolution with KAN encoding for point cloud understanding.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.fields.geometry_field_3d import GeometryField3D
from oafes.core.fields.color_field_3d import ColorField3D
from oafes.core.fields.feature_field_3d import FeatureField3D
from oafes.core.fields.potential_field_3d import PotentialField3D

from oafes.core.hierarchy.micro_scale_3d import MicroEvolution3D
from oafes.core.hierarchy.meso_scale_3d import MesoEvolution3D
from oafes.core.hierarchy.macro_scale_3d import MacroEvolution3D


class OAFES3D(nn.Module):
    """
    3D OAFES model for point cloud processing.
    
    Architecture:
    1. Initialize four fields from point cloud (geometry, color, feature, potential)
    2. Evolve fields through micro-scale evolution (preserve details)
    3. Evolve fields through meso-scale evolution (structure propagation)
    4. Evolve fields through macro-scale evolution (semantic integration)
    5. Aggregate evolved fields for classification
    """

    def __init__(
        self,
        num_classes: int = 40,
        in_channels: int = 3,
        field_channels: Dict[str, int] = None,
        kan_hidden_dims: list = None,
        k_neighbors: int = 16,
        field_consistency_weight: float = 0.01,
    ):
        """
        Args:
            num_classes: Number of output classes
            in_channels: Input point cloud channels (3 for XYZ, 6 for XYZ+RGB)
            field_channels: Output channels for each field
            kan_hidden_dims: KAN hidden dimensions
            k_neighbors: Number of KNN neighbors
            field_consistency_weight: Weight for field consistency loss
        """
        super().__init__()
        
        if field_channels is None:
            field_channels = {"geometry": 16, "color": 16, "feature": 32, "potential": 16}
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [64, 32]
        
        self.field_channels = field_channels
        self.k = k_neighbors
        self.field_consistency_weight = field_consistency_weight
        
        # Four field encoders
        self.geometry_field = GeometryField3D(
            in_channels=in_channels,
            field_channels=field_channels["geometry"],
            kan_hidden_dims=kan_hidden_dims,
            k_neighbors=k_neighbors,
        )
        
        self.color_field = ColorField3D(
            in_channels=in_channels,
            field_channels=field_channels["color"],
            kan_hidden_dims=kan_hidden_dims,
            k_neighbors=k_neighbors,
        )
        
        self.feature_field = FeatureField3D(
            in_channels=in_channels,
            field_channels=field_channels["feature"],
            kan_hidden_dims=kan_hidden_dims,
            k_neighbors=k_neighbors,
        )
        
        self.potential_field = PotentialField3D(
            num_classes=num_classes,
            field_channels=field_channels["potential"],
            kan_hidden_dims=kan_hidden_dims,
        )
        
        # Evolution layers
        total_geo_color = field_channels["geometry"] + field_channels["color"]
        self.micro_evolution = MicroEvolution3D(
            diffusion_coef=0.02,
            reaction_rate=0.8,
            k_neighbors=k_neighbors,
        )
        
        self.meso_evolution = MesoEvolution3D(
            diffusion_coef=0.05,
            reaction_rate=0.5,
            coupling_strength=0.15,
            field_channels=field_channels,
            k_neighbors=k_neighbors,
        )
        
        self.macro_evolution = MacroEvolution3D(
            diffusion_coef=0.08,
            reaction_rate=0.3,
            coupling_strength=0.25,
            field_channels=field_channels,
            k_neighbors=k_neighbors,
        )
        
        # Classification head
        total_channels = sum(field_channels.values())
        self.classifier = nn.Sequential(
            nn.Conv1d(total_channels, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Conv1d(256, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def initialize_fields(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Initialize four fields from point cloud.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C]
            labels: Optional class labels [B]
            
        Returns:
            Dict of initialized fields
        """
        fields = {}
        
        fields["geometry"] = self.geometry_field(points, features)
        fields["color"] = self.color_field(points, features)
        fields["feature"] = self.feature_field(points, features)
        fields["potential"] = self.potential_field(points, labels)
        
        return fields

    def compute_field_consistency(self, fields: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute field consistency loss.
        
        Measures similarity between fields to encourage coherent evolution.
        
        Args:
            fields: Dict of field tensors
            
        Returns:
            Consistency loss (scalar)
        """
        field_list = list(fields.values())
        loss = 0.0
        count = 0
        
        for i in range(len(field_list)):
            for j in range(i + 1, len(field_list)):
                # Reshape to match channel dimensions
                f_i = field_list[i]
                f_j = field_list[j]
                
                if f_i.shape[1] != f_j.shape[1]:
                    f_j_mean = f_j.mean(dim=1, keepdim=True).expand(-1, f_i.shape[1], -1)
                else:
                    f_j_mean = f_j
                
                diff = (f_i - f_j_mean) ** 2
                loss = loss + diff.mean()
                count += 1
        
        return loss / max(count, 1)

    def forward(
        self,
        points: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass for point cloud classification.
        
        Args:
            points: Point coordinates [B, N, 3]
            features: Point features [B, N, C] (default: points if None)
            labels: Optional class labels [B]
            
        Returns:
            Dict with logits, fields, and loss
        """
        if features is None:
            features = points
        
        # Initialize fields
        fields = self.initialize_fields(points, features, labels)
        
        # Evolve fields
        fields = self.micro_evolution(fields, points)
        fields = self.meso_evolution(fields, points)
        fields = self.macro_evolution(fields, points)
        
        # Concatenate all fields
        field_list = [
            fields["geometry"],
            fields["color"],
            fields["feature"],
            fields["potential"],
        ]
        combined = torch.cat(field_list, dim=1)  # [B, total_channels, N]
        
        # Classification
        logits = self.classifier(combined)  # [B, num_classes]
        
        # Compute consistency loss
        consistency_loss = self.compute_field_consistency(fields)
        
        return {
            "logits": logits,
            "fields": fields,
            "consistency_loss": consistency_loss,
        }
