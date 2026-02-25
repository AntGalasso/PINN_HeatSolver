"""
utils/metrics.py
=================
Validation metrics for the PINN solution.

Metrics implemented:
    1. Relative L² error
    2. Absolute L² error
    3. Energy decay E(t) = (1/2) ∫₀¹ u²(x,t) dx

Mathematical definitions:
    Relative L² error:
        ε = ‖u_θ - u_exact‖_{L²} / ‖u_exact‖_{L²}

        Approximated on a uniform grid:
        ε ≈ ‖U_pred - U_exact‖_F / ‖U_exact‖_F
        (F = Frobenius norm)

    Energy (thermal energy content of the rod):
        E(t) = (1/2) ∫₀¹ u²(x, t) dx
        ≈ (Δx / 2) ∑_i u²(x_i, t)

        For u0 = sin(πx) the exact decay is:
        E(t) = (1/4) exp(-2 α π² t)
        — exponential decay with rate 2 α π².

Physical meaning:
    The energy measures the total thermal energy stored in the rod (up to
    material constants).  It must be monotonically decreasing for the heat
    equation with zero boundary conditions, making it a useful sanity check.
"""

import torch
import numpy as np
from typing import Tuple, Optional


def l2_error(u_pred: torch.Tensor,
             u_exact: torch.Tensor) -> Tuple[float, float]:
    """
    Compute absolute and relative L² errors between predicted and exact solution.

    Args:
        u_pred  : (N,) or (Nx, Nt) predicted solution
        u_exact : (N,) or (Nx, Nt) exact solution

    Returns:
        abs_err : absolute L² error  ‖u_pred - u_exact‖₂
        rel_err : relative L² error  ‖u_pred - u_exact‖₂ / ‖u_exact‖₂

    Numerical note:
        We use the Frobenius norm as a discrete proxy for the L² norm on the
        uniform evaluation grid.
    """
    diff = u_pred - u_exact
    abs_err = torch.norm(diff).item()
    denom   = torch.norm(u_exact).item()
    rel_err = abs_err / (denom + 1e-12)
    return abs_err, rel_err


def energy_decay(u_grid: torch.Tensor,
                 x_vals: torch.Tensor) -> torch.Tensor:
    """
    Compute the discrete energy E(t) = (Δx/2) ∑_i u²(x_i, t) for each t.

    Physical meaning:
        E(t) is proportional to the thermal energy stored in the rod.  For
        the heat equation with zero Dirichlet BCs it must decay monotonically.

    Args:
        u_grid : (Nx, Nt) tensor — solution on a spatial grid at Nt time steps
        x_vals : (Nx,) tensor   — spatial grid points (uniform)

    Returns:
        E : (Nt,) tensor of energy values

    Analytical reference (for u0 = sin(πx)):
        E(t) = (1/4) exp(-2 α π² t)
    """
    dx = (x_vals[-1] - x_vals[0]) / (len(x_vals) - 1)
    # Trapezoidal rule approximation of ∫₀¹ u² dx
    E = 0.5 * dx * torch.sum(u_grid ** 2, dim=0)   # sum over spatial axis
    return E


def pointwise_error(u_pred: torch.Tensor,
                    u_exact: torch.Tensor) -> torch.Tensor:
    """
    Compute pointwise |u_pred - u_exact| for visualisation.

    Args:
        u_pred, u_exact : same shape tensors

    Returns:
        error : absolute pointwise error, same shape
    """
    return torch.abs(u_pred - u_exact)
