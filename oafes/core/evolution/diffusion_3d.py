"""
3D diffusion term computation for OAFES point cloud PDE evolution.
Implements diffusion on point cloud using KNN graph Laplacian.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_graph_laplacian(
    field: torch.Tensor,
    points: torch.Tensor,
    k: int = 16,
    boundary_type: str = "neumann",
) -> torch.Tensor:
    """
    Compute graph Laplacian on point cloud using KNN.
    
    For each point p_i:
    L(phi)(p_i) = sum_{j in N(i)} w_ij * (phi(p_j) - phi(p_i))
    
    where w_ij = exp(-||p_i - p_j||^2 / sigma^2)
    
    Args:
        field: Input field [B, C, N]
        points: Point coordinates [B, N, 3]
        k: Number of neighbors
        boundary_type: Boundary condition type
        
    Returns:
        Graph Laplacian [B, C, N]
    """
    B, C, N = field.shape
    k = min(k, N - 1)
    
    # Compute pairwise distances
    dist = torch.cdist(points, points)  # [B, N, N]
    
    # Get k nearest neighbors
    _, knn_idx = torch.topk(dist, k + 1, largest=False, dim=-1)
    knn_idx = knn_idx[:, :, 1:]  # Remove self, [B, N, k]
    
    # Gather neighbor coordinates and distances
    # Use gather to properly index along dimension 2
    neighbor_dists = torch.gather(dist, dim=2, index=knn_idx)  # [B, N, k]
    
    # Compute weights (Gaussian kernel)
    sigma = neighbor_dists.mean(dim=-1, keepdim=True)  # [B, N, 1]
    weights = torch.exp(-neighbor_dists ** 2 / (2 * sigma ** 2 + 1e-8))  # [B, N, k]
    
    # Gather neighbor field values
    field_trans = field.transpose(1, 2)  # [B, N, C]
    batch_range = torch.arange(B, device=field.device)
    
    # neighbor_fields[b, i, j, c] = field_trans[b, knn_idx[b, i, j], c]
    neighbor_fields = field_trans[batch_range[:, None, None], knn_idx]  # [B, N, k, C]
    
    # Compute Laplacian
    # L(phi)(p_i) = sum_j w_ij * (phi(p_j) - phi(p_i))
    field_center = field_trans.unsqueeze(2).expand(-1, -1, k, -1)  # [B, N, k, C]
    diff = neighbor_fields - field_center  # [B, N, k, C]
    
    weighted_diff = weights.unsqueeze(-1) * diff  # [B, N, k, C]
    laplacian = weighted_diff.sum(dim=2)  # [B, N, C]
    
    return laplacian.transpose(1, 2)  # [B, C, N]


def compute_point_gradient(
    field: torch.Tensor,
    points: torch.Tensor,
    k: int = 16,
) -> torch.Tensor:
    """
    Compute gradient magnitude on point cloud.
    
    Uses local linear approximation to estimate gradient at each point.
    
    Args:
        field: Input field [B, C, N]
        points: Point coordinates [B, N, 3]
        k: Number of neighbors
        
    Returns:
        Gradient magnitude [B, C, N]
    """
    B, C, N = field.shape
    k = min(k, N - 1)
    
    # Compute pairwise distances
    dist = torch.cdist(points, points)  # [B, N, N]
    
    # Get k nearest neighbors
    _, knn_idx = torch.topk(dist, k + 1, largest=False, dim=-1)
    knn_idx = knn_idx[:, :, 1:]  # [B, N, k]
    
    # Gather neighbor points and field values
    batch_range = torch.arange(B, device=points.device)
    neighbor_points = points[batch_range[:, None, None], knn_idx]  # [B, N, k, 3]
    center_points = points.unsqueeze(2).expand(-1, -1, k, -1)  # [B, N, k, 3]
    
    # Relative positions
    rel_pos = neighbor_points - center_points  # [B, N, k, 3]
    
    # Field differences
    field_trans = field.transpose(1, 2)  # [B, N, C]
    neighbor_fields = field_trans[batch_range[:, None, None], knn_idx]  # [B, N, k, C]
    field_center = field_trans.unsqueeze(2).expand(-1, -1, k, -1)  # [B, N, k, C]
    field_diff = neighbor_fields - field_center  # [B, N, k, C]
    
    # Estimate gradient using least squares
    # For each point, solve: min ||A * grad - b||^2
    # where A = rel_pos [B, N, k, 3], b = field_diff [B, N, k, C]
    
    # Simplified: use average directional derivative
    dist_norm = rel_pos.norm(dim=-1, keepdim=True) + 1e-8  # [B, N, k, 1]
    dir_deriv = field_diff / dist_norm  # [B, N, k, C]
    
    # Weight by distance (closer points more important)
    weights = 1.0 / dist_norm  # [B, N, k, 1]
    weights = weights / weights.sum(dim=2, keepdim=True)  # Normalize
    
    weighted_deriv = (weights * dir_deriv).sum(dim=2)  # [B, N, C]
    
    return weighted_deriv.abs().transpose(1, 2)  # [B, C, N]


class DiffusionOperator3D(nn.Module):
    """
    3D diffusion operator for point clouds.
    
    Computes: D_i = K_d^i(Phi_i, x) · L_Phi_i
    
    where L is the graph Laplacian on the point cloud.
    """

    def __init__(
        self,
        base_diffusion_coef: float = 0.1,
        adaptive: bool = True,
        anisotropy_strength: float = 0.5,
        k_neighbors: int = 16,
    ):
        super().__init__()
        
        self.base_diffusion_coef = base_diffusion_coef
        self.adaptive = adaptive
        self.anisotropy_strength = anisotropy_strength
        self.k = k_neighbors
        
        if adaptive:
            self.coef_network = nn.Sequential(
                nn.Linear(1, 16),
                nn.SiLU(),
                nn.Linear(16, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

    def compute_diffusion_coefficient(
        self,
        field: torch.Tensor,
        gradient_mag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute spatially varying diffusion coefficient."""
        B, C, N = field.shape
        
        if self.adaptive and hasattr(self, 'coef_network'):
            # Use field mean as input
            field_mean = field.mean(dim=1, keepdim=True).transpose(1, 2)  # [B, N, 1]
            coef = self.coef_network(field_mean)  # [B, N, 1]
            coef = coef.transpose(1, 2).expand(-1, C, -1)  # [B, C, N]
        else:
            coef = torch.full((B, C, N), self.base_diffusion_coef, device=field.device)
            
        if gradient_mag is not None:
            edge_stopping = torch.exp(-gradient_mag ** 2 / (2 * 0.1 ** 2))
            coef = coef * (1 - self.anisotropy_strength + self.anisotropy_strength * edge_stopping)
            
        return coef

    def forward(
        self,
        field: torch.Tensor,
        points: torch.Tensor,
        gradient_mag: Optional[torch.Tensor] = None,
        boundary_type: str = "neumann",
    ) -> torch.Tensor:
        """
        Compute diffusion term on point cloud.
        
        Args:
            field: Input field [B, C, N]
            points: Point coordinates [B, N, 3]
            gradient_mag: Optional gradient magnitude
            boundary_type: Boundary condition type
            
        Returns:
            Diffusion term [B, C, N]
        """
        coef = self.compute_diffusion_coefficient(field, gradient_mag)
        laplacian = compute_graph_laplacian(field, points, self.k, boundary_type)
        
        return coef * laplacian


class MultiScaleDiffusion3D(nn.Module):
    """Multi-scale diffusion operator for point clouds."""

    def __init__(
        self,
        base_diffusion_coef: float = 0.1,
        scales: tuple = (1, 2, 4),
        k_neighbors: int = 16,
    ):
        super().__init__()
        self.scales = scales
        
        self.operators = nn.ModuleList([
            DiffusionOperator3D(
                base_diffusion_coef * (2 ** s),
                adaptive=True,
                k_neighbors=k_neighbors * (s + 1)
            )
            for s in range(len(scales))
        ])

    def forward(self, field: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale diffusion on point cloud.
        
        Args:
            field: Input field [B, C, N]
            points: Point coordinates [B, N, 3]
            
        Returns:
            Combined diffusion result
        """
        result = torch.zeros_like(field)
        
        for op in self.operators:
            result = result + op(field, points) / len(self.operators)
            
        return result
