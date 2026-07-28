"""
Full KAN (Kolmogorov-Arnold Network) implementation for OAFES.
Implements learnable spline-based activation functions with efficient vectorized computation.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayer(nn.Module):
    """
    KAN layer with spline activations.
    y = W_base * x + spline(x)
    
    Each output dimension has its own set of spline coefficients for each input feature.
    Uses per-output splines: phi_j(x_i) -> sum over i -> y_j
    """

    def __init__(self, in_features: int, out_features: int, grid_size: int = 5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        
        self.num_knots = grid_size + 1
        
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        
        self.spline_coeff = nn.Parameter(torch.zeros(in_features, out_features, self.num_knots))
        
        knots = torch.linspace(-1, 1, self.num_knots)
        self.register_buffer('knots_buffer', knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, in_feat = x.shape
        
        base_out = F.linear(x, self.base_weight)
        
        x_clamped = torch.clamp(x, -1.0, 1.0)
        pos = ((x_clamped + 1.0) / 2.0 * self.grid_size).clamp(0, self.grid_size - 0.001)
        idx = pos.floor().long()
        t = (pos - idx.float()).clamp(0.0, 1.0)
        
        idx_clamped = idx.clamp(0, self.num_knots - 2)
        idx_next = (idx_clamped + 1).clamp(0, self.num_knots - 1)
        
        c = self.spline_coeff  # [in_feat, out_feat, num_knots]
        
        # Vectorized gather: expand indices to [in_feat, out_feat, N]
        idx_exp = idx_clamped.T.unsqueeze(1).expand(-1, self.out_features, -1)  # [in_feat, out_feat, N]
        gathered = torch.gather(c, dim=2, index=idx_exp)  # [in_feat, out_feat, N]
        gathered = gathered.permute(2, 0, 1)  # [N, in_feat, out_feat]
        
        idx_next_exp = idx_next.T.unsqueeze(1).expand(-1, self.out_features, -1)
        gathered_next = torch.gather(c, dim=2, index=idx_next_exp)
        gathered_next = gathered_next.permute(2, 0, 1)  # [N, in_feat, out_feat]
        
        t_exp = t.unsqueeze(2)  # [N, in_feat, 1]
        spline_vals = (1 - t_exp) * gathered + t_exp * gathered_next  # [N, in_feat, out_feat]
        spline_out = spline_vals.sum(dim=1)  # [N, out_feat]
        
        return base_out + 0.1 * spline_out


class KAN(nn.Module):
    """
    Multi-layer Kolmogorov-Arnold Network.
    """

    def __init__(
        self,
        layers_hidden: List[int],
        grid_size: int = 5,
    ):
        super().__init__()
        self.layers_hidden = layers_hidden
        
        self.layers = nn.ModuleList()
        for i in range(len(layers_hidden) - 1):
            self.layers.append(KANLayer(
                in_features=layers_hidden[i],
                out_features=layers_hidden[i + 1],
                grid_size=grid_size,
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.silu(x)
        return x


class KANFieldEncoder(nn.Module):
    """KAN-based encoder for field initialization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        grid_size: int = 5,
    ):
        super().__init__()
        
        layers = [input_dim] + hidden_dims + [output_dim]
        
        self.kan = KAN(
            layers_hidden=layers,
            grid_size=grid_size,
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, H, W, C = x.shape
            x_flat = x.reshape(-1, C)
            out_flat = self.kan(x_flat)
            out = out_flat.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        elif x.dim() == 3:
            B, N, C = x.shape
            x_flat = x.reshape(-1, C)
            out_flat = self.kan(x_flat)
            out = out_flat.reshape(B, N, -1)
        else:
            out = self.kan(x)
        return out


class KANResonator(nn.Module):
    """KAN network for cross-modal resonance computation."""

    def __init__(
        self,
        field_dim: int,
        text_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        grid_size: int = 5,
    ):
        super().__init__()
        
        input_dim = field_dim + text_dim
        layers = [input_dim] + hidden_dims + [output_dim]
        
        self.kan = KAN(
            layers_hidden=layers,
            grid_size=grid_size,
        )
        
        self.proj_field = nn.Linear(field_dim, field_dim)
        self.proj_text = nn.Linear(text_dim, text_dim)

    def forward(self, field_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        field_proj = self.proj_field(field_features)
        text_proj = self.proj_text(text_features)
        combined = torch.cat([field_proj, text_proj], dim=-1)
        
        B, N, C = combined.shape
        combined_flat = combined.reshape(-1, C)
        
        out_flat = self.kan(combined_flat)
        out = out_flat.reshape(B, N, -1)
        
        return out


class KANProjector(nn.Module):
    """KAN-based projector for LLM interface."""

    def __init__(
        self,
        input_dim: int,
        llm_hidden_dim: int = 4096,
        num_tokens: int = 256,
        grid_size: int = 5,
    ):
        super().__init__()
        
        self.llm_hidden_dim = llm_hidden_dim
        self.num_tokens = num_tokens
        
        self.kan = KAN(
            layers_hidden=[input_dim, input_dim * 2, llm_hidden_dim],
            grid_size=grid_size,
        )
        
        self.token_proj = nn.Linear(input_dim, num_tokens)
        self.layer_norm = nn.LayerNorm(llm_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, H, W, C = x.shape
            x_flat = x.reshape(-1, C)
        elif x.dim() == 3:
            B, N, C = x.shape
            x_flat = x.reshape(-1, C)
        else:
            B = x.shape[0]
            x_flat = x
            
        out_flat = self.kan(x_flat)
        
        if out_flat.dim() == 2:
            out = out_flat.reshape(B, -1, self.llm_hidden_dim)
        else:
            out = out_flat
            
        out = self.layer_norm(out)
        
        return out
