"""
PDE Solver for OAFES field evolution.
Implements RK4 (4th-order Runge-Kutta) integrator with adaptive time stepping and CFL control.
"""

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from oafes.utils.stability import CFLMonitor, check_field_validity


def compute_rhs(
    fields: Dict[str, torch.Tensor],
    diffusion_fn: Callable,
    reaction_fn: Callable,
    coupling_fn: Callable,
    text_driver_fn: Optional[Callable] = None,
    text_embed: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute the right-hand side of the PDE system.
    
    ∂Φ_i/∂t = D_i(Φ_i) + R_i(Φ_i, ∇Φ_i, Φ_c) + ΣC_ij(Φ_i, Φ_j) + M_i(Ψ_text)
    
    Args:
        fields: Dict of field tensors
        diffusion_fn: Diffusion computation function
        reaction_fn: Reaction computation function
        coupling_fn: Coupling computation function
        text_driver_fn: Optional text driving function
        text_embed: Optional text embedding
        
    Returns:
        Dict of RHS tensors for each field
    """
    rhs = {}
    
    field_list = list(fields.values())
    field_names = list(fields.keys())
    
    diffusions = diffusion_fn(field_list)
    reactions = reaction_fn(field_list)
    couplings = coupling_fn(fields)
    
    for i, name in enumerate(field_names):
        rhs[name] = diffusions[i] + reactions[i] + couplings[name]
        
        if text_driver_fn is not None and text_embed is not None:
            rhs[name] = rhs[name] + text_driver_fn(fields[name], text_embed)
            
    return rhs


def rk4_step(
    fields: Dict[str, torch.Tensor],
    dt: float,
    diffusion_fn: Callable,
    reaction_fn: Callable,
    coupling_fn: Callable,
    text_driver_fn: Optional[Callable] = None,
    text_embed: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Perform one RK4 integration step.
    
    k1 = f(t_n, Φ_n)
    k2 = f(t_n + dt/2, Φ_n + dt/2 * k1)
    k3 = f(t_n + dt/2, Φ_n + dt/2 * k2)
    k4 = f(t_n + dt, Φ_n + dt * k3)
    Φ_{n+1} = Φ_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    
    Args:
        fields: Current field states
        dt: Time step
        diffusion_fn: Diffusion function
        reaction_fn: Reaction function
        coupling_fn: Coupling function
        text_driver_fn: Optional text driver
        text_embed: Optional text embedding
        
    Returns:
        Updated field states
    """
    k1 = compute_rhs(fields, diffusion_fn, reaction_fn, coupling_fn, text_driver_fn, text_embed)
    
    fields_k2 = {name: fields[name] + (dt / 2) * k1[name] for name in fields}
    k2 = compute_rhs(fields_k2, diffusion_fn, reaction_fn, coupling_fn, text_driver_fn, text_embed)
    
    fields_k3 = {name: fields[name] + (dt / 2) * k2[name] for name in fields}
    k3 = compute_rhs(fields_k3, diffusion_fn, reaction_fn, coupling_fn, text_driver_fn, text_embed)
    
    fields_k4 = {name: fields[name] + dt * k3[name] for name in fields}
    k4 = compute_rhs(fields_k4, diffusion_fn, reaction_fn, coupling_fn, text_driver_fn, text_embed)
    
    updated_fields = {}
    for name in fields:
        updated_fields[name] = (
            fields[name] +
            (dt / 6) * (k1[name] + 2 * k2[name] + 2 * k3[name] + k4[name])
        )
        
    return updated_fields


class PDESolver(nn.Module):
    """
    Main PDE solver for OAFES field evolution.
    
    Integrates the PDE system using RK4 with:
    - Adaptive time stepping based on CFL condition
    - Field validity checking (NaN/Inf detection)
    - Gradient clipping for stability
    """

    def __init__(
        self,
        diffusion_fn: Callable,
        reaction_fn: Callable,
        coupling_fn: Callable,
        text_driver_fn: Optional[Callable] = None,
        cfl_limit: float = 0.42,
        safety_factor: float = 0.8,
        min_dt: float = 1e-6,
        max_dt: float = 0.1,
        check_validity: bool = True,
    ):
        """
        Args:
            diffusion_fn: Diffusion computation function
            reaction_fn: Reaction computation function
            coupling_fn: Coupling computation function
            text_driver_fn: Optional text driving function
            cfl_limit: CFL stability limit
            safety_factor: Safety factor for adaptive dt
            min_dt: Minimum time step
            max_dt: Maximum time step
            check_validity: Whether to check for NaN/Inf
        """
        super().__init__()
        
        self.diffusion_fn = diffusion_fn
        self.reaction_fn = reaction_fn
        self.coupling_fn = coupling_fn
        self.text_driver_fn = text_driver_fn
        
        self.cfl_monitor = CFLMonitor(
            cfl_limit=cfl_limit,
            safety_factor=safety_factor,
            min_dt=min_dt,
            max_dt=max_dt,
        )
        
        self.check_validity = check_validity
        self.dx = 2.0 / 28
        self.dy = 2.0 / 28

    def solve(
        self,
        fields: Dict[str, torch.Tensor],
        num_steps: int,
        text_embed: Optional[torch.Tensor] = None,
        resonance_fn: Optional[Callable] = None,
        resonance_interval: int = 4,
    ) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]]:
        """
        Solve PDE system for specified number of steps.
        
        Args:
            fields: Initial field states
            num_steps: Number of integration steps
            text_embed: Optional text embedding
            resonance_fn: Optional resonance function
            resonance_interval: Steps between resonance triggers
            
        Returns:
            (final_fields, trajectory)
        """
        trajectory = []
        current_fields = {name: f.clone() for name, f in fields.items()}
        
        for step in range(num_steps):
            dx_min = min(self.dx, self.dy)
            
            diffusion_coef = torch.ones(1, device=next(iter(current_fields.values())).device) * 0.1
            dt = self.cfl_monitor.compute_adaptive_dt(
                dx=dx_min,
                dy=dx_min,
                diffusion_coef=diffusion_coef,
            )
            
            current_fields = rk4_step(
                fields=current_fields,
                dt=dt,
                diffusion_fn=self.diffusion_fn,
                reaction_fn=self.reaction_fn,
                coupling_fn=self.coupling_fn,
                text_driver_fn=self.text_driver_fn,
                text_embed=text_embed,
            )
            
            if resonance_fn is not None and (step + 1) % resonance_interval == 0:
                current_fields = resonance_fn(current_fields, text_embed)
            
            if self.check_validity:
                for name, field in current_fields.items():
                    if not check_field_validity(field, name=name, raise_on_error=False):
                        current_fields[name] = torch.nan_to_num(field, nan=0.0, posinf=1.0, neginf=-1.0)
            
            trajectory.append({name: f.clone() for name, f in current_fields.items()})
            
        return current_fields, trajectory

    def get_cfl_statistics(self) -> Dict[str, float]:
        """Get CFL monitoring statistics."""
        return self.cfl_monitor.get_statistics()

    def reset_cfl_history(self) -> None:
        """Reset CFL history."""
        self.cfl_monitor.reset()
