"""
Text driving term computation for OAFES PDE evolution.
Implements external potential field guidance through text embeddings.
"""

from typing import Optional

import torch
import torch.nn as nn


class SSMConditioning(nn.Module):
    """
    Simplified State Space Model for spatial conditioning.
    
    Implements spatial propagation of text guidance through
    a linear dynamical system approximation.
    """

    def __init__(
        self,
        input_dim: int,
        state_dim: int = 64,
        output_dim: int = 16,
    ):
        """
        Args:
            input_dim: Input feature dimension
            state_dim: SSM state dimension
            output_dim: Output dimension
        """
        super().__init__()
        
        self.state_dim = state_dim
        
        self.A = nn.Parameter(torch.randn(state_dim, state_dim) * 0.1)
        self.B = nn.Linear(input_dim, state_dim)
        self.C = nn.Linear(state_dim, output_dim)
        self.D = nn.Linear(input_dim, output_dim)
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        nn.init.orthogonal_(self.A)
        nn.init.xavier_uniform_(self.B.weight)
        nn.init.zeros_(self.B.bias)
        nn.init.xavier_uniform_(self.C.weight)
        nn.init.zeros_(self.C.bias)
        nn.init.xavier_uniform_(self.D.weight)
        nn.init.zeros_(self.D.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through SSM.
        
        Args:
            x: Input [B, N, input_dim]
            
        Returns:
            Output [B, N, output_dim]
        """
        B, N, _ = x.shape
        
        state = torch.zeros(B, self.state_dim, device=x.device)
        outputs = []
        
        for i in range(N):
            state = torch.matmul(state, self.A.T) + self.B(x[:, i, :])
            out = self.C(state) + self.D(x[:, i, :])
            outputs.append(out)
            
        return torch.stack(outputs, dim=1)


class TextDrivingTerm(nn.Module):
    """
    Text driving module for field evolution.
    
    Computes: M_i = SSM_cond(x, Φ_i) ⊙ (W_i · Ψ_text) + KAN_align(Φ_i, Ψ_text)
    
    This module integrates text guidance into field evolution by:
    - Projecting text embeddings to spatial potential
    - Using SSM for spatial propagation
    - Aligning field and text representations
    """

    def __init__(
        self,
        text_embed_dim: int = 512,
        field_channels: int = 8,
        ssm_state_dim: int = 64,
        driving_strength: float = 0.5,
        use_text: bool = True,
    ):
        """
        Args:
            text_embed_dim: Text embedding dimension
            field_channels: Number of field channels
            ssm_state_dim: SSM state dimension
            driving_strength: Strength of text driving
            use_text: Whether to use text conditioning
        """
        super().__init__()
        
        self.use_text = use_text
        self.driving_strength = driving_strength
        self.text_embed_dim = text_embed_dim
        
        self.text_proj = nn.Sequential(
            nn.Linear(text_embed_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, field_channels),
        )
        
        self.ssm = SSMConditioning(
            input_dim=field_channels,
            state_dim=ssm_state_dim,
            output_dim=field_channels,
        )
        
        self.alignment_network = nn.Sequential(
            nn.Conv2d(field_channels * 2, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, field_channels, kernel_size=1),
        )
        
        self.field_weight = nn.Parameter(torch.ones(field_channels))
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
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
        field: torch.Tensor,
        text_embed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute text driving term.
        
        Args:
            field: Current field [B, C, H, W]
            text_embed: Optional text embedding [B, text_embed_dim]
            
        Returns:
            Driving term [B, C, H, W]
        """
        if not self.use_text or text_embed is None:
            return torch.zeros_like(field)
        
        B, C, H, W = field.shape
        
        text_features = self.text_proj(text_embed)
        text_spatial = text_features.view(B, C, 1, 1).expand(-1, -1, H, W)
        
        ssm_input = text_spatial.permute(0, 2, 3, 1).reshape(B, H * W, C)
        ssm_output = self.ssm(ssm_input)
        ssm_spatial = ssm_output.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        aligned_input = torch.cat([field, text_spatial], dim=1)
        aligned = self.alignment_network(aligned_input)
        
        driving = self.driving_strength * (ssm_spatial * self.field_weight.view(1, C, 1, 1) + aligned)
        
        return driving


class LabelConditioning(nn.Module):
    """
    Simplified label conditioning for classification tasks (e.g., MNIST).
    
    Converts class labels to potential field guidance.
    """

    def __init__(
        self,
        num_classes: int = 10,
        embed_dim: int = 32,
        field_channels: int = 8,
    ):
        """
        Args:
            num_classes: Number of classes
            embed_dim: Label embedding dimension
            field_channels: Field channel count
        """
        super().__init__()
        
        self.embedding = nn.Embedding(num_classes, embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.SiLU(),
            nn.Linear(64, field_channels),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        nn.init.xavier_uniform_(self.embedding.weight)
        for m in self.proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        labels: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """
        Convert labels to spatial potential.
        
        Args:
            labels: Class labels [B]
            height: Output height
            width: Output width
            
        Returns:
            Spatial potential [B, field_channels, H, W]
        """
        B = labels.shape[0]
        embed = self.embedding(labels)
        features = self.proj(embed)
        spatial = features.view(B, -1, 1, 1).expand(-1, -1, height, width)
        return spatial
