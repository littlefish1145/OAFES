"""
Diffusion term computation for OAFES PDE evolution.
Implements anisotropic diffusion operator with adaptive coefficients.
"""

from typing import Optional

import torch
import torch.nn as nn

from oafes.utils.boundary import apply_neumann_boundary


def compute_laplacian(
    field: torch.Tensor,
    boundary_type: str = "neumann",
) -> torch.Tensor:
    """
    Compute discrete Laplacian operator (5-point stencil).
    
    ∇²φ = (φ[i+1,j] + φ[i-1,j] + φ[i,j+1] + φ[i,j-1] - 4φ[i,j]) / dx²
    
    Args:
        field: Input field [B, C, H, W]
        boundary_type: Boundary condition type
        
    Returns:
        Laplacian [B, C, H, W]
    """
    B, C, H, W = field.shape
    
    if boundary_type == "neumann":
        padded = apply_neumann_boundary(field)
    else:
        padded = torch.nn.functional.pad(field, (1, 1, 1, 1), mode='constant', value=0)
    
    laplacian = (
        padded[:, :, 2:, 1:-1] +
        padded[:, :, :-2, 1:-1] +
        padded[:, :, 1:-1, 2:] +
        padded[:, :, 1:-1, :-2] -
        4 * field
    )
    
    return laplacian


def compute_gradient(
    field: torch.Tensor,
    boundary_type: str = "neumann",
) -> torch.Tensor:
    """
    Compute gradient of field using central differences.
    
    Args:
        field: Input field [B, C, H, W]
        boundary_type: Boundary condition type
        
    Returns:
        Gradient tensor [B, 2*C, H, W] (concatenated grad_x, grad_y)
    """
    if boundary_type == "neumann":
        padded = apply_neumann_boundary(field)
    else:
        padded = torch.nn.functional.pad(field, (1, 1, 1, 1), mode='constant', value=0)
    
    grad_y = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) / 2.0
    grad_x = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) / 2.0
    
    return torch.cat([grad_x, grad_y], dim=1)


def compute_gradient_magnitude(field: torch.Tensor) -> torch.Tensor:
    """
    Compute gradient magnitude |∇φ|.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        Gradient magnitude [B, C, H, W]
    """
    grad = compute_gradient(field)
    C = field.shape[1]
    grad_x = grad[:, :C, :, :]
    grad_y = grad[:, C:, :, :]
    
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)


class DiffusionOperator(nn.Module):
    """
    Anisotropic diffusion operator.
    
    Computes: D_i = K_d^i(Φ_i, x) · ΔΦ_i
    
    The diffusion coefficient K_d can be:
    - Constant (isotropic)
    - Spatially varying (anisotropic)
    - Field-dependent (nonlinear)
    """

    def __init__(
        self,
        base_diffusion_coef: float = 0.1,
        adaptive: bool = True,
        anisotropy_strength: float = 0.5,
    ):
        """
        Args:
            base_diffusion_coef: Base diffusion coefficient
            adaptive: Whether to use adaptive diffusion
            anisotropy_strength: Strength of anisotropy (0=isotropic, 1=fully anisotropic)
        """
        super().__init__()
        
        self.base_diffusion_coef = base_diffusion_coef
        self.adaptive = adaptive
        self.anisotropy_strength = anisotropy_strength
        
        if adaptive:
            self.coef_network = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),
            )

    def compute_diffusion_coefficient(
        self,
        field: torch.Tensor,
        gradient_mag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute spatially varying diffusion coefficient.
        
        Args:
            field: Input field [B, C, H, W]
            gradient_mag: Optional precomputed gradient magnitude
            
        Returns:
            Diffusion coefficient [B, C, H, W]
        """
        B, C, H, W = field.shape
        
        if self.adaptive and hasattr(self, 'coef_network'):
            coef = self.coef_network(field.mean(dim=1, keepdim=True))
            coef = coef.expand(-1, C, -1, -1)
        else:
            coef = torch.full((B, C, H, W), self.base_diffusion_coef, device=field.device)
            
        if gradient_mag is not None:
            edge_stopping = torch.exp(-gradient_mag ** 2 / (2 * 0.1 ** 2))
            coef = coef * (1 - self.anisotropy_strength + self.anisotropy_strength * edge_stopping)
            
        return coef

    def forward(
        self,
        field: torch.Tensor,
        gradient_mag: Optional[torch.Tensor] = None,
        boundary_type: str = "neumann",
    ) -> torch.Tensor:
        """
        Compute diffusion term D_i.
        
        Args:
            field: Input field [B, C, H, W]
            gradient_mag: Optional gradient magnitude
            boundary_type: Boundary condition type
            
        Returns:
            Diffusion term [B, C, H, W]
        """
        coef = self.compute_diffusion_coefficient(field, gradient_mag)
        laplacian = compute_laplacian(field, boundary_type)
        
        return coef * laplacian


class MultiScaleDiffusion(nn.Module):
    """Multi-scale diffusion operator for hierarchical processing."""

    def __init__(
        self,
        base_diffusion_coef: float = 0.1,
        scales: tuple = (1, 2, 4),
    ):
        """
        Args:
            base_diffusion_coef: Base diffusion coefficient
            scales: Scale factors for multi-scale processing
        """
        super().__init__()
        self.scales = scales
        
        self.operators = nn.ModuleList([
            DiffusionOperator(base_diffusion_coef * (2 ** s), adaptive=True)
            for s in range(len(scales))
        ])

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale diffusion.
        
        Args:
            field: Input field [B, C, H, W]
            
        Returns:
            Combined diffusion result
        """
        result = torch.zeros_like(field)
        
        for i, (scale, op) in enumerate(zip(self.scales, self.operators)):
            if scale == 1:
                result += op(field) / len(self.scales)
            else:
                downsampled = torch.nn.functional.avg_pool2d(field, kernel_size=scale, stride=scale)
                diffused = op(downsampled)
                upsampled = torch.nn.functional.interpolate(
                    diffused, size=field.shape[2:], mode='bilinear', align_corners=True
                )
                result += upsampled / len(self.scales)
                
        return result
