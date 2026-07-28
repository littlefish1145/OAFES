"""
Semantic collapse module for OAFES.
Aggregates evolved fields into a unified semantic representation for LLM interface.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class GaussianKernel(nn.Module):
    """Gaussian kernel for weighted spatial aggregation."""

    def __init__(self, sigma: float = 0.5, learnable: bool = True):
        super().__init__()
        self.sigma = nn.Parameter(torch.tensor(sigma), requires_grad=learnable)

    def forward(self, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        diff = x - mu.unsqueeze(1)
        sq_dist = (diff ** 2).sum(dim=-1)
        return torch.exp(-0.5 * sq_dist / (self.sigma ** 2))


class SemanticCollapse(nn.Module):
    """
    Unified semantic collapse module.
    """

    def __init__(
        self,
        field_weights: Dict[str, float] = None,
        num_tokens: int = 64,
        llm_hidden_dim: int = 256,
        kan_input_dim: int = 40,
        gaussian_sigma: float = 0.5,
    ):
        super().__init__()
        
        if field_weights is None:
            field_weights = {"geometry": 0.25, "color": 0.2, "feature": 0.35, "potential": 0.2}
            
        self.field_weights = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(weight), requires_grad=True)
            for name, weight in field_weights.items()
        })
        
        self.num_tokens = num_tokens
        self.llm_hidden_dim = llm_hidden_dim
        
        self.gaussian_kernel = GaussianKernel(sigma=gaussian_sigma)
        
        self.observation_kan = nn.Sequential(
            nn.Linear(kan_input_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, llm_hidden_dim),
        )
        
        self.token_generator = nn.Sequential(
            nn.Linear(kan_input_dim, 128),
            nn.SiLU(),
            nn.Linear(128, num_tokens),
        )
        
        self.layer_norm = nn.LayerNorm(llm_hidden_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, num_tokens, llm_hidden_dim) * 0.02)

    def aggregate_fields(self, fields: Dict[str, torch.Tensor]) -> torch.Tensor:
        weighted_fields = []
        for name, field in fields.items():
            if name in self.field_weights:
                w = self.field_weights[name]
                weighted_fields.append(w * field)
                
        if not weighted_fields:
            return next(iter(fields.values()))
            
        return torch.cat(weighted_fields, dim=1)

    def compute_attention_weighted_mean(self, field: torch.Tensor) -> torch.Tensor:
        B, C, H, W = field.shape
        
        spatial_attention = (field ** 2).mean(dim=1)
        spatial_attention = torch.nn.functional.softmax(
            spatial_attention.view(B, -1), dim=-1
        ).view(B, H, W)
        
        coords_y = torch.linspace(-1, 1, H, device=field.device)
        coords_x = torch.linspace(-1, 1, W, device=field.device)
        yy, xx = torch.meshgrid(coords_y, coords_x, indexing='ij')
        
        mu_y = (spatial_attention * yy).sum(dim=(1, 2))
        mu_x = (spatial_attention * xx).sum(dim=(1, 2))
        
        return torch.stack([mu_y, mu_x], dim=1)

    def forward(self, fields: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = next(iter(fields.values())).shape[0]
        _, _, H, W = next(iter(fields.values())).shape
        device = next(iter(fields.values())).device
        
        aggregated = self.aggregate_fields(fields)
        C_agg = aggregated.shape[1]
        
        mu = self.compute_attention_weighted_mean(aggregated)
        
        coords_y = torch.linspace(-1, 1, H, device=device)
        coords_x = torch.linspace(-1, 1, W, device=device)
        yy, xx = torch.meshgrid(coords_y, coords_x, indexing='ij')
        coords = torch.stack([yy, xx], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        coords_flat = coords.view(B, H * W, 2)
        
        mu_2d = mu
        diff = coords_flat - mu_2d.unsqueeze(1)
        sq_dist = (diff ** 2).sum(dim=-1)
        kernel_values = torch.exp(-0.5 * sq_dist / (self.gaussian_kernel.sigma ** 2))
        
        aggregated_flat = aggregated.permute(0, 2, 3, 1).reshape(B, H * W, C_agg)
        
        if C_agg < self.observation_kan[0].in_features:
            padding = torch.zeros(B, H * W, self.observation_kan[0].in_features - C_agg, device=device)
            aggregated_flat = torch.cat([aggregated_flat, padding], dim=-1)
        elif C_agg > self.observation_kan[0].in_features:
            aggregated_flat = aggregated_flat[:, :, :self.observation_kan[0].in_features]
            
        observed = self.observation_kan(aggregated_flat)
        
        weighted_observed = observed * kernel_values.unsqueeze(-1)
        Z = weighted_observed.sum(dim=1) / (kernel_values.sum(dim=1, keepdim=True) + 1e-8)
        
        token_weights = torch.softmax(self.token_generator(aggregated_flat), dim=1)
        tokens = torch.matmul(token_weights.transpose(1, 2), observed)
        
        tokens = self.layer_norm(tokens + self.positional_encoding[:, :tokens.shape[1], :])
        
        return tokens


class ClassificationHead(nn.Module):
    """Classification head for OAFES output."""

    def __init__(self, input_dim: int = 256, num_classes: int = 10, hidden_dim: int = 128):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled = tokens.mean(dim=1)
        return self.head(pooled)
