"""
Stability utilities for OAFES field evolution.
Implements CFL condition monitoring and gradient clipping for numerical stability.
"""

from typing import Dict, Optional, Tuple

import torch


class CFLMonitor:
    """Monitor and enforce CFL (Courant-Friedrichs-Lewy) stability condition."""

    def __init__(
        self,
        cfl_limit: float = 0.42,
        safety_factor: float = 0.8,
        min_dt: float = 1e-6,
        max_dt: float = 0.1,
    ):
        """
        Args:
            cfl_limit: Maximum CFL number for stability
            safety_factor: Safety factor for adaptive dt
            min_dt: Minimum time step
            max_dt: Maximum time step
        """
        self.cfl_limit = cfl_limit
        self.safety_factor = safety_factor
        self.min_dt = min_dt
        self.max_dt = max_dt
        self.history: list = []

    def compute_cfl_number(
        self,
        dt: float,
        dx: float,
        diffusion_coef: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Compute CFL number for the current state.
        
        For diffusion: CFL = D * dt / dx^2
        For advection: CFL = |v| * dt / dx
        
        Args:
            dt: Current time step
            dx: Grid spacing
            diffusion_coef: Diffusion coefficient tensor
            velocity: Optional velocity field
            
        Returns:
            CFL number
        """
        max_diffusion = diffusion_coef.abs().max().item()
        cfl_diffusion = max_diffusion * dt / (dx ** 2)
        
        cfl_advection = 0.0
        if velocity is not None:
            max_velocity = velocity.abs().max().item()
            cfl_advection = max_velocity * dt / dx
            
        return max(cfl_diffusion, cfl_advection)

    def compute_adaptive_dt(
        self,
        dx: float,
        dy: float,
        diffusion_coef: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Compute adaptive time step based on CFL condition.
        
        Args:
            dx: Grid spacing in x
            dy: Grid spacing in y
            diffusion_coef: Diffusion coefficient tensor
            velocity: Optional velocity field
            
        Returns:
            Adaptive time step
        """
        dx_min = min(dx, dy)
        max_diffusion = diffusion_coef.abs().max().item()
        
        if max_diffusion > 1e-10:
            dt_diffusion = self.cfl_limit * dx_min ** 2 / max_diffusion
        else:
            dt_diffusion = self.max_dt
            
        if velocity is not None:
            max_velocity = velocity.abs().max().item()
            if max_velocity > 1e-10:
                dt_advection = self.cfl_limit * dx_min / max_velocity
                dt = min(dt_diffusion, dt_advection)
            else:
                dt = dt_diffusion
        else:
            dt = dt_diffusion
            
        dt *= self.safety_factor
        dt = max(self.min_dt, min(self.max_dt, dt))
        
        self.history.append(dt)
        return dt

    def check_stability(
        self,
        field: torch.Tensor,
        dt: float,
        dx: float,
    ) -> Tuple[bool, float]:
        """
        Check if current state is stable.
        
        Args:
            field: Current field state
            dt: Time step
            dx: Grid spacing
            
        Returns:
            (is_stable, cfl_number)
        """
        laplacian_est = compute_laplacian_estimate(field)
        max_laplacian = laplacian_est.abs().max().item()
        
        if max_laplacian > 1e-10:
            cfl = dt * max_laplacian / (dx ** 2)
        else:
            cfl = 0.0
            
        is_stable = cfl <= self.cfl_limit
        return is_stable, cfl

    def get_statistics(self) -> Dict[str, float]:
        """Get CFL history statistics."""
        if not self.history:
            return {"mean_dt": 0.0, "min_dt": 0.0, "max_dt": 0.0}
            
        return {
            "mean_dt": sum(self.history) / len(self.history),
            "min_dt": min(self.history),
            "max_dt": max(self.history),
            "num_steps": len(self.history),
        }

    def reset(self) -> None:
        """Reset history."""
        self.history.clear()


def clip_gradients(
    model: torch.nn.Module,
    max_norm: float = 1.0,
    norm_type: float = 2.0,
) -> float:
    """
    Clip gradients to prevent exploding gradients.
    
    Args:
        model: Model to clip gradients for
        max_norm: Maximum gradient norm
        norm_type: Norm type (2 for L2)
        
    Returns:
        Total norm before clipping
    """
    parameters = [p for p in model.parameters() if p.grad is not None]
    
    if not parameters:
        return 0.0
        
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), norm_type) for p in parameters]),
        norm_type,
    )
    
    clip_coef = max_norm / (total_norm + 1e-6)
    
    if clip_coef < 1:
        for p in parameters:
            p.grad.detach().mul_(clip_coef)
            
    return total_norm.item()


def check_field_validity(
    field: torch.Tensor,
    name: str = "field",
    raise_on_error: bool = False,
) -> bool:
    """
    Check if field contains valid values (no NaN/Inf).
    
    Args:
        field: Field tensor to check
        name: Field name for error messages
        raise_on_error: Whether to raise exception on invalid values
        
    Returns:
        True if field is valid
    """
    has_nan = torch.isnan(field).any().item()
    has_inf = torch.isinf(field).any().item()
    
    if has_nan or has_inf:
        error_msg = f"Field '{name}' contains invalid values: NaN={has_nan}, Inf={has_inf}"
        if raise_on_error:
            raise ValueError(error_msg)
        return False
        
    return True


def compute_laplacian_estimate(field: torch.Tensor) -> torch.Tensor:
    """
    Compute approximate Laplacian for stability analysis.
    
    Args:
        field: Input field [B, C, H, W]
        
    Returns:
        Laplacian estimate
    """
    laplacian = torch.zeros_like(field)
    
    laplacian[:, :, 1:-1, 1:-1] = (
        field[:, :, 2:, 1:-1] + 
        field[:, :, :-2, 1:-1] + 
        field[:, :, 1:-1, 2:] + 
        field[:, :, 1:-1, :-2] - 
        4 * field[:, :, 1:-1, 1:-1]
    )
    
    return laplacian


def safe_divide(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Safe division with epsilon to avoid division by zero.
    
    Args:
        numerator: Numerator tensor
        denominator: Denominator tensor
        epsilon: Small constant for numerical stability
        
    Returns:
        Division result
    """
    return numerator / (denominator + epsilon)


def clamp_field(
    field: torch.Tensor,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> torch.Tensor:
    """
    Clamp field values to valid range.
    
    Args:
        field: Input field
        min_val: Minimum value (None for no lower bound)
        max_val: Maximum value (None for no upper bound)
        
    Returns:
        Clamped field
    """
    if min_val is not None and max_val is not None:
        return torch.clamp(field, min=min_val, max=max_val)
    elif min_val is not None:
        return torch.clamp(field, min=min_val)
    elif max_val is not None:
        return torch.clamp(field, max=max_val)
    else:
        return field
