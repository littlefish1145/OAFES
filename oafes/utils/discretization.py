"""
Grid discretization utilities for OAFES.
Provides grid creation, coordinate generation, and resolution management.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def create_grid(
    height: int,
    width: int,
    depth: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    normalize: bool = True,
) -> torch.Tensor:
    """
    Create a regular grid of coordinates.
    
    Args:
        height: Grid height
        width: Grid width
        depth: Optional grid depth for 3D
        device: Target device
        normalize: Whether to normalize coordinates to [-1, 1]
        
    Returns:
        Grid tensor of shape [H, W, 2] or [H, W, D, 3]
    """
    if depth is None:
        if normalize:
            y = torch.linspace(-1, 1, height, device=device)
            x = torch.linspace(-1, 1, width, device=device)
        else:
            y = torch.arange(height, dtype=torch.float32, device=device)
            x = torch.arange(width, dtype=torch.float32, device=device)
            
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        grid = torch.stack([yy, xx], dim=-1)
    else:
        if normalize:
            y = torch.linspace(-1, 1, height, device=device)
            x = torch.linspace(-1, 1, width, device=device)
            z = torch.linspace(-1, 1, depth, device=device)
        else:
            y = torch.arange(height, dtype=torch.float32, device=device)
            x = torch.arange(width, dtype=torch.float32, device=device)
            z = torch.arange(depth, dtype=torch.float32, device=device)
            
        yy, xx, zz = torch.meshgrid(y, x, z, indexing='ij')
        grid = torch.stack([yy, xx, zz], dim=-1)
        
    return grid


def create_normalized_coords(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create normalized coordinate tensor for batch processing.
    
    Args:
        batch_size: Batch size
        height: Height
        width: Width
        device: Target device
        
    Returns:
        Coordinate tensor [B, 2, H, W]
    """
    grid = create_grid(height, width, device=device, normalize=True)
    coords = grid.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
    return coords


def resize_grid(
    field: torch.Tensor,
    new_height: int,
    new_width: int,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Resize a field to new resolution.
    
    Args:
        field: Input field [B, C, H, W]
        new_height: Target height
        new_width: Target width
        mode: Interpolation mode
        align_corners: Whether to align corners
        
    Returns:
        Resized field [B, C, new_H, new_W]
    """
    return F.interpolate(
        field,
        size=(new_height, new_width),
        mode=mode,
        align_corners=align_corners,
    )


def create_multiscale_grids(
    base_height: int,
    base_width: int,
    scales: Tuple[int, ...] = (1, 2, 4),
    device: torch.device = torch.device("cpu"),
) -> list:
    """
    Create multi-scale grids for hierarchical processing.
    
    Args:
        base_height: Base height
        base_width: Base width
        scales: Scale factors (higher = coarser)
        device: Target device
        
    Returns:
        List of grids at different resolutions
    """
    grids = []
    for scale in scales:
        h = base_height // scale
        w = base_width // scale
        grids.append(create_grid(h, w, device=device))
    return grids


def compute_grid_spacing(height: int, width: int) -> Tuple[float, float]:
    """
    Compute grid spacing for PDE discretization.
    
    Args:
        height: Grid height
        width: Grid width
        
    Returns:
        Tuple of (dx, dy) spacing values
    """
    dx = 2.0 / (width - 1)
    dy = 2.0 / (height - 1)
    return dx, dy


def expand_to_grid(
    data: torch.Tensor,
    height: int,
    width: int,
    channel_dim: int = -1,
) -> torch.Tensor:
    """
    Expand point data to grid format.
    
    Args:
        data: Point data [B, N, C] or [B, C]
        height: Target height
        width: Target width
        channel_dim: Channel dimension index
        
    Returns:
        Grid data [B, C, H, W]
    """
    if data.dim() == 2:
        B, C = data.shape
        return data.view(B, C, 1, 1).expand(-1, -1, height, width)
    elif data.dim() == 3:
        B, N, C = data.shape
        if N == height * width:
            return data.permute(0, 2, 1).reshape(B, C, height, width)
        else:
            raise ValueError(f"Cannot reshape {N} points to {height}x{width} grid")
    else:
        raise ValueError(f"Unsupported data dimension: {data.dim()}")
