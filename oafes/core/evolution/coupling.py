"""
Field coupling term computation for OAFES PDE evolution.
Implements inter-field resonance coupling for cross-field interactions.
"""

from typing import Optional

import torch
import torch.nn as nn


def compute_resonance_similarity(
    field_i: torch.Tensor,
    field_j: torch.Tensor,
    sigma: float = 0.5,
) -> torch.Tensor:
    """
    Compute resonance similarity between two fields.
    
    Res(Φ_i, Φ_j) = exp(-||Φ_i - Φ_j||^2 / σ^2)
    
    Args:
        field_i: First field [B, C_i, H, W]
        field_j: Second field [B, C_j, H, W]
        sigma: Similarity width parameter
        
    Returns:
        Similarity tensor [B, 1, H, W]
    """
    C_i = field_i.shape[1]
    C_j = field_j.shape[1]
    
    if C_i != C_j:
        if C_i < C_j:
            field_i = torch.nn.functional.pad(field_i, (0, 0, 0, 0, 0, C_j - C_i))
        else:
            field_j = torch.nn.functional.pad(field_j, (0, 0, 0, 0, 0, C_i - C_j))
    
    diff = field_i - field_j
    sq_diff = (diff ** 2).mean(dim=1, keepdim=True)
    
    return torch.exp(-sq_diff / (sigma ** 2))


class FieldCoupling(nn.Module):
    """
    Inter-field coupling operator.
    
    Computes: C_ij = α_ij · K_c^{ij}(Φ_i, Φ_j) · Res(Φ_i, Φ_j)
    
    The coupling coefficient K_c is learned through a small network,
    and the resonance similarity measures field alignment.
    """

    def __init__(
        self,
        field_i_channels: int,
        field_j_channels: int,
        coupling_strength: float = 0.1,
        sigma: float = 0.5,
        learnable_sigma: bool = True,
    ):
        """
        Args:
            field_i_channels: Channels of source field
            field_j_channels: Channels of target field
            coupling_strength: Base coupling coefficient α_ij
            sigma: Similarity width
            learnable_sigma: Whether sigma is learnable
        """
        super().__init__()
        
        self.coupling_strength = coupling_strength
        self.sigma = nn.Parameter(
            torch.tensor(sigma),
            requires_grad=learnable_sigma,
        )
        
        self.coupling_network = nn.Sequential(
            nn.Conv2d(field_i_channels + field_j_channels, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        field_i: torch.Tensor,
        field_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute coupling term C_ij.
        
        Args:
            field_i: Source field [B, C_i, H, W]
            field_j: Target field [B, C_j, H, W]
            
        Returns:
            Coupling term [B, C_i, H, W]
        """
        B, C_i, H, W = field_i.shape
        C_j = field_j.shape[1]
        
        if H != field_j.shape[2] or W != field_j.shape[3]:
            field_j = torch.nn.functional.interpolate(
                field_j, size=(H, W), mode='bilinear', align_corners=True
            )
        
        combined = torch.cat([field_i, field_j], dim=1)
        K_c = self.coupling_network(combined)
        
        similarity = compute_resonance_similarity(field_i, field_j, sigma=self.sigma.item())
        
        coupling = self.coupling_strength * K_c * similarity
        
        return coupling.expand_as(field_i)


class FullCouplingMatrix(nn.Module):
    """
    Full coupling matrix for all field pairs.
    
    Manages coupling between all pairs of fields (g, c, f, p).
    """

    def __init__(
        self,
        field_channels: dict,
        base_coupling_strength: float = 0.1,
        sigma: float = 0.5,
    ):
        """
        Args:
            field_channels: Dict mapping field name to channel count
            base_coupling_strength: Base coupling strength
            sigma: Similarity width
        """
        super().__init__()
        
        field_names = list(field_channels.keys())
        self.field_names = field_names
        
        self.couplings = nn.ModuleDict()
        
        for i, name_i in enumerate(field_names):
            for j, name_j in enumerate(field_names):
                if i != j:
                    key = f"{name_i}_to_{name_j}"
                    self.couplings[key] = FieldCoupling(
                        field_i_channels=field_channels[name_i],
                        field_j_channels=field_channels[name_j],
                        coupling_strength=base_coupling_strength,
                        sigma=sigma,
                    )
        
        self.alpha_matrix = nn.ParameterDict({
            f"{name_i}_to_{name_j}": nn.Parameter(
                torch.tensor(base_coupling_strength),
                requires_grad=True,
            )
            for i, name_i in enumerate(field_names)
            for j, name_j in enumerate(field_names)
            if i != j
        })

    def forward(
        self,
        fields: dict,
    ) -> dict:
        """
        Compute all coupling terms.
        
        Args:
            fields: Dict mapping field name to tensor
            
        Returns:
            Dict mapping field name to total coupling input
        """
        coupling_inputs = {name: torch.zeros_like(field) for name, field in fields.items()}
        
        for key, coupling_op in self.couplings.items():
            name_i, name_j = key.split("_to_")
            alpha = self.alpha_matrix[key]
            
            coupling_term = coupling_op(fields[name_i], fields[name_j])
            coupling_inputs[name_j] = coupling_inputs[name_j] + alpha * coupling_term
            
        return coupling_inputs
