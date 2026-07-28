"""
Boundary conditions for OAFES field evolution.
Implements Neumann and Dirichlet boundary conditions for PDE solvers.
"""

from typing import Optional, Union

import torch
import torch.nn.functional as F


def apply_neumann_boundary(
    field: torch.Tensor,
    gradient: float = 0.0,
) -> torch.Tensor:
    """
    Apply Neumann (zero-gradient) boundary conditions.
    
    Pads the field to maintain zero normal derivative at boundaries.
    
    Args:
        field: Input field [B, C, H, W]
        gradient: Boundary gradient value (default 0 = zero-flux)
        
    Returns:
        Padded field [B, C, H+2, W+2] with Neumann BC
    """
    return F.pad(field, pad=(1, 1, 1, 1), mode="replicate")


def apply_dirichlet_boundary(
    field: torch.Tensor,
    boundary_value: Union[float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """
    Apply Dirichlet (fixed-value) boundary conditions.
    
    Pads the field with fixed values at boundaries.
    
    Args:
        field: Input field [B, C, H, W]
        boundary_value: Fixed boundary value
        
    Returns:
        Padded field [B, C, H+2, W+2] with Dirichlet BC
    """
    return F.pad(field, pad=(1, 1, 1, 1), mode="constant", value=boundary_value)


def apply_periodic_boundary(field: torch.Tensor) -> torch.Tensor:
    """
    Apply periodic boundary conditions.
    
    Wraps the field around at boundaries.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        Padded field [B, C, H+2, W+2] with periodic BC
    """
    return F.pad(field, pad=(1, 1, 1, 1), mode="circular")


def enforce_boundary_after_update(
    original: torch.Tensor,
    updated: torch.Tensor,
    boundary_type: str = "neumann",
    boundary_value: Optional[float] = None,
) -> torch.Tensor:
    """
    Enforce boundary conditions after an update step.
    
    Args:
        original: Original field before update
        updated: Updated field (may violate BC)
        boundary_type: Type of boundary ('neumann', 'dirichlet', 'periodic')
        boundary_value: Value for Dirichlet BC
        
    Returns:
        Field with enforced boundary conditions
    """
    if boundary_type == "neumann":
        return apply_neumann_boundary(original) + (updated - apply_neumann_boundary(original))
    elif boundary_type == "dirichlet":
        value = boundary_value if boundary_value is not None else 0.0
        result = apply_dirichlet_boundary(updated, boundary_value=value)
        return result
    elif boundary_type == "periodic":
        return apply_periodic_boundary(updated)
    else:
        raise ValueError(f"Unknown boundary type: {boundary_type}")


def compute_boundary_gradient(
    field: torch.Tensor,
    boundary_type: str = "neumann",
) -> torch.Tensor:
    """
    Compute gradient at boundaries.
    
    Args:
        field: Input field [B, C, H, W]
        boundary_type: Boundary type
        
    Returns:
        Boundary gradients
    """
    B, C, H, W = field.shape
    
    if boundary_type == "neumann":
        grad_left = field[:, :, :, 1] - field[:, :, :, 0]
        grad_right = field[:, :, :, -1] - field[:, :, :, -2]
        grad_top = field[:, :, 1, :] - field[:, :, 0, :]
        grad_bottom = field[:, :, -1, :] - field[:, :, -2, :]
        
        return torch.stack([grad_left, grad_right, grad_top, grad_bottom], dim=-1)
    else:
        return torch.zeros(B, C, 4, device=field.device)


def create_boundary_mask(
    height: int,
    width: int,
    boundary_width: int = 1,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a binary mask indicating boundary regions.
    
    Args:
        height: Grid height
        width: Grid width
        boundary_width: Width of boundary region in pixels
        device: Target device
        
    Returns:
        Binary mask [H, W] (1 at boundaries, 0 elsewhere)
    """
    mask = torch.zeros(height, width, device=device)
    
    mask[:boundary_width, :] = 1
    mask[-boundary_width:, :] = 1
    mask[:, :boundary_width] = 1
    mask[:, -boundary_width:] = 1
    
    return mask


def apply_boundary_mask(
    field: torch.Tensor,
    mask: torch.Tensor,
    boundary_value: float = 0.0,
) -> torch.Tensor:
    """
    Apply boundary mask to field.
    
    Args:
        field: Input field [B, C, H, W]
        mask: Boundary mask [H, W] or [B, 1, H, W]
        boundary_value: Value to set at boundaries
        
    Returns:
        Field with masked boundary values
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0).expand(field.shape[0], field.shape[1], -1, -1)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1).expand(-1, field.shape[1], -1, -1)
        
    return field * (1 - mask) + boundary_value * mask
