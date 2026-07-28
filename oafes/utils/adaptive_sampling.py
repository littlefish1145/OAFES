"""
Adaptive sampling utilities for OAFES.
Implements gradient-driven adaptive sampling for efficient field computation.
"""

from typing import Optional, Tuple

import torch


def compute_gradient_magnitude(field: torch.Tensor) -> torch.Tensor:
    """
    Compute gradient magnitude of a field.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        Gradient magnitude [B, 1, H, W]
    """
    grad_y = torch.zeros_like(field)
    grad_x = torch.zeros_like(field)
    
    grad_y[:, :, 1:-1, :] = (field[:, :, 2:, :] - field[:, :, :-2, :]) / 2.0
    grad_x[:, :, :, 1:-1] = (field[:, :, :, 2:] - field[:, :, :, :-2]) / 2.0
    
    magnitude = torch.sqrt(grad_y ** 2 + grad_x ** 2 + 1e-8)
    
    return magnitude.mean(dim=1, keepdim=True)


def sample_high_gradient_regions(
    field: torch.Tensor,
    threshold: Optional[float] = None,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    """
    Sample regions with high gradient magnitude.
    
    Args:
        field: Input field [B, C, H, W]
        threshold: Gradient threshold (auto-computed if None)
        top_k: Number of top regions to sample
        
    Returns:
        Binary mask of high gradient regions [B, 1, H, W]
    """
    magnitude = compute_gradient_magnitude(field)
    
    if threshold is None:
        threshold = magnitude.mean() + magnitude.std()
        
    mask = (magnitude > threshold).float()
    
    if top_k is not None:
        B, _, H, W = mask.shape
        flat_mag = magnitude.view(B, -1)
        flat_mask = mask.view(B, -1)
        
        top_values, _ = torch.topk(flat_mag, top_k, dim=-1)
        min_top_value = top_values[:, -1:]
        
        flat_mask = (flat_mag >= min_top_value).float()
        mask = flat_mask.view(B, 1, H, W)
        
    return mask


def compute_adaptive_weights(
    field: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Compute adaptive sampling weights based on gradient.
    
    Args:
        field: Input field [B, C, H, W]
        temperature: Softmax temperature
        
    Returns:
        Normalized weights [B, 1, H, W]
    """
    magnitude = compute_gradient_magnitude(field)
    
    flat_mag = magnitude.view(magnitude.shape[0], -1)
    weights = torch.softmax(flat_mag / temperature, dim=-1)
    
    return weights.view_as(magnitude)


def create_sampling_mask(
    field: torch.Tensor,
    num_samples: int,
    strategy: str = "gradient",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create sampling mask for efficient computation.
    
    Args:
        field: Input field [B, C, H, W]
        num_samples: Number of samples to select
        strategy: Sampling strategy ('gradient', 'random', 'uniform')
        
    Returns:
        (indices, weights) for sampled positions
    """
    B, C, H, W = field.shape
    
    if strategy == "gradient":
        magnitude = compute_gradient_magnitude(field).view(B, -1)
        weights = torch.softmax(magnitude, dim=-1)
        indices = torch.multinomial(weights, num_samples, replacement=True)
    elif strategy == "random":
        weights = torch.ones(B, H * W, device=field.device) / (H * W)
        indices = torch.multinomial(weights, num_samples, replacement=True)
    elif strategy == "uniform":
        all_indices = torch.arange(H * W, device=field.device).unsqueeze(0).expand(B, -1)
        indices = all_indices[:, ::max(1, (H * W) // num_samples)][:, :num_samples]
        weights = torch.ones(B, num_samples, device=field.device) / num_samples
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
        
    return indices, weights


def refine_sampling(
    field: torch.Tensor,
    coarse_mask: torch.Tensor,
    refinement_factor: float = 2.0,
) -> torch.Tensor:
    """
    Refine sampling mask based on local gradient analysis.
    
    Args:
        field: Input field
        coarse_mask: Initial sampling mask
        refinement_factor: Factor to increase samples in high-gradient regions
        
    Returns:
        Refined sampling mask
    """
    magnitude = compute_gradient_magnitude(field)
    
    local_mean = torch.nn.functional.avg_pool2d(magnitude, kernel_size=3, stride=1, padding=1)
    local_ratio = magnitude / (local_mean + 1e-8)
    
    refined_mask = coarse_mask * torch.clamp(local_ratio * refinement_factor, 0.0, 1.0)
    
    return refined_mask


def adaptive_grid_resolution(
    field: torch.Tensor,
    base_resolution: Tuple[int, int],
    max_resolution: Tuple[int, int],
    gradient_threshold: float = 0.1,
) -> Tuple[int, int]:
    """
    Determine adaptive grid resolution based on field complexity.
    
    Args:
        field: Input field
        base_resolution: Minimum resolution (H, W)
        max_resolution: Maximum resolution (H, W)
        gradient_threshold: Threshold for resolution increase
        
    Returns:
        Optimal resolution (H, W)
    """
    magnitude = compute_gradient_magnitude(field)
    avg_gradient = magnitude.mean().item()
    
    base_h, base_w = base_resolution
    max_h, max_w = max_resolution
    
    if avg_gradient > gradient_threshold:
        scale = min(avg_gradient / gradient_threshold, 4.0)
        h = min(int(base_h * scale), max_h)
        w = min(int(base_w * scale), max_w)
    else:
        h, w = base_resolution
        
    return h, w
