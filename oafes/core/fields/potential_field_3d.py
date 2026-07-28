"""
3D Potential field (Phi_p) for OAFES point clouds.
Encodes external guidance information (class labels, conditions) as a potential field.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.core.kan_network import KANFieldEncoder


class PotentialField3D(nn.Module):
    """
    3D Potential field encoder (Phi_p) for point clouds.
    
    Encodes external guidance (class labels, conditions) into a potential field:
    - Class embedding projection
    - Spatial modulation
    - Position encoding
    - KAN-based feature extraction
    """

    def __init__(
        self,
        num_classes: int = 40,
        field_channels: int = 16,
        kan_hidden_dims: list = None,
        grid_size: int = 5,
        noise_std: float = 0.02,
    ):
        super().__init__()
        
        if kan_hidden_dims is None:
            kan_hidden_dims = [64, 32]
            
        self.noise_std = noise_std
        self.num_classes = num_classes
        
        # Class embedding
        self.class_embed = nn.Embedding(num_classes, 64)
        self.class_proj = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        )
        
        # KAN for with labels (16 + 3 = 19 dims)
        self.kan_encoder_with_labels = KANFieldEncoder(
            input_dim=19,  # class_features + position
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        # KAN for without labels (just 3 dims)
        self.kan_encoder_no_labels = KANFieldEncoder(
            input_dim=3,  # just position
            hidden_dims=kan_hidden_dims,
            output_dim=field_channels,
            grid_size=grid_size,
        )
        
        self.field_channels = field_channels
        
        # Spatial modulation
        self.spatial_modulation = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, field_channels),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def forward(
        self,
        points: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode potential field from class labels.
        
        Args:
            points: Point coordinates [B, N, 3]
            labels: Class labels [B] (optional)
            
        Returns:
            Potential field [B, field_channels, N]
        """
        B, N, _ = points.shape
        device = points.device
        
        if labels is not None:
            # Class embedding
            class_emb = self.class_embed(labels)  # [B, 64]
            class_features = self.class_proj(class_emb)  # [B, 16]
            
            # Expand to all points
            class_spatial = class_features.unsqueeze(1).expand(-1, N, -1)  # [B, N, 16]
            
            # Combine with position
            features = torch.cat([class_spatial, points], dim=-1)
            
            # Encode with KAN
            field = self.kan_encoder_with_labels(features)  # [B, N, field_channels]
        else:
            # No guidance, just position
            field = self.kan_encoder_no_labels(points)  # [B, N, field_channels]
        
        # Add noise
        noise = torch.randn(B, N, self.field_channels, device=device) * self.noise_std
        field = field + noise
        
        return field.transpose(1, 2)  # [B, field_channels, N]

    def update_with_label(
        self,
        field: torch.Tensor,
        labels: torch.Tensor,
        strength: float = 0.1,
    ) -> torch.Tensor:
        """
        Update field with class label guidance.
        
        Args:
            field: Current field [B, C, N]
            labels: Class labels [B]
            strength: Update strength
            
        Returns:
            Updated field [B, C, N]
        """
        B, C, N = field.shape
        
        class_emb = self.class_embed(labels)
        class_features = self.class_proj(class_emb)
        
        # Spatial modulation
        update = self.spatial_modulation(class_features.unsqueeze(1).expand(-1, N, -1))
        update = update.transpose(1, 2) * strength
        
        return field + update
