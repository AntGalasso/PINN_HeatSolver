"""
pde/heat_equation.py
=====================
Concrete implementation of the 1D Heat Equation for PINNs.

Strong form (PDE):
    u_t = α u_xx,   x ∈ [0, 1],  t ∈ [0, T]

Boundary conditions (Dirichlet, homogeneous):
    u(0, t) = 0
    u(1, t) = 0

Initial condition:
    u(x, 0) = u0(x)

Physical meaning:
    α [m²/s] is the thermal diffusivity: α = k / (ρ c_p), where k is thermal
    conductivity, ρ density, and c_p specific heat capacity.  The equation
    describes how heat diffuses through a 1-D rod whose ends are kept at zero
    temperature.  High α ⟹ fast diffusion; low α ⟹ slow diffusion.

Analytical solution (for u0(x) = sin(πx)):
    u(x, t) = exp(-α π² t) sin(πx)
    This is the fundamental mode of the Fourier series solution obtained via
    separation of variables.  It decays exponentially in time, confirming that
    heat dissipates from the rod.

PINN residual:
    r(x,t) = u_t - α u_xx
    Computed with PyTorch autograd so that gradients flow through the MLP.

Numerical note:
    Automatic differentiation computes exact gradients of the network (not
    finite-difference approximations), so the PDE residual is evaluated
    consistently with the neural network computation.
"""

import torch
from .base_pde import BasePDE


class HeatEquation(BasePDE):
    """
    1D Heat Equation:  u_t = α u_xx

    Args:
        alpha    : thermal diffusivity α > 0
        u0_fn    : callable u0(x) → torch.Tensor, the initial condition.
                   Defaults to sin(πx).
        T        : final time (used only for documentation; sampling is
                   handled by the collocation sampler).
    """

    def __init__(self, alpha: float = 0.01,
                 u0_fn=None,
                 T: float = 1.0):
        self.alpha = alpha
        self.T = T
        # Default initial condition: first Fourier mode sin(πx)
        self.u0_fn = u0_fn if u0_fn is not None else (
            lambda x: torch.sin(torch.pi * x)
        )

    # ------------------------------------------------------------------
    # PDE RESIDUAL  r = u_t - α u_xx
    # ------------------------------------------------------------------
    def pde_residual(self, model: torch.nn.Module,
                     x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate r(x, t) = u_t(x,t) - α u_xx(x,t) using autograd.

        Physical interpretation:
            r = 0  means the network perfectly satisfies Fourier's law of heat
            conduction at the collocation point (x, t).

        Numerical note:
            torch.autograd.grad with create_graph=True keeps the computation
            graph alive so that the loss can be differentiated with respect to θ
            during the outer optimisation step.

        Args:
            model : MLP u_θ(x, t)
            x     : (N, 1) tensor, spatial coords, requires_grad=True
            t     : (N, 1) tensor, temporal coords, requires_grad=True

        Returns:
            residual : (N, 1) tensor
        """
        u = model(x, t)  # shape (N, 1)

        # First-order time derivative: u_t
        u_t = torch.autograd.grad(
            u, t,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        # First-order spatial derivative: u_x
        u_x = torch.autograd.grad(
            u, x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]

        # Second-order spatial derivative: u_xx
        u_xx = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True
        )[0]

        # Strong-form residual: r = u_t - α u_xx
        return u_t - self.alpha * u_xx

    # ------------------------------------------------------------------
    # BOUNDARY RESIDUAL  u(0,t) = 0  and  u(1,t) = 0
    # ------------------------------------------------------------------
    def boundary_residual(self, model: torch.nn.Module,
                          x_bc: torch.Tensor,
                          t_bc: torch.Tensor) -> torch.Tensor:
        """
        Compute the Dirichlet BC residual: u_θ(x_bc, t_bc) - 0 = u_θ(x_bc, t_bc).

        Physical interpretation:
            The rod ends are kept at temperature 0 (e.g. immersed in ice water).
            The residual penalises any deviation from this constraint.

        Args:
            model : MLP u_θ(x, t)
            x_bc  : (N_bc, 1) — mixture of x=0 and x=1 boundary points
            t_bc  : (N_bc, 1) — corresponding time coordinates

        Returns:
            residual : (N_bc, 1)
        """
        return model(x_bc, t_bc)   # target is 0

    # ------------------------------------------------------------------
    # INITIAL CONDITION RESIDUAL  u(x, 0) = u0(x)
    # ------------------------------------------------------------------
    def initial_residual(self, model: torch.nn.Module,
                         x_ic: torch.Tensor) -> torch.Tensor:
        """
        Compute u_θ(x_ic, 0) - u0(x_ic).

        Physical interpretation:
            At t=0 the temperature distribution is prescribed by u0.  This loss
            term anchors the solution to the correct initial temperature profile.

        Args:
            model : MLP u_θ(x, t)
            x_ic  : (N_ic, 1) — spatial coordinates at t = 0

        Returns:
            residual : (N_ic, 1)
        """
        t_zero = torch.zeros_like(x_ic)
        u_pred = model(x_ic, t_zero)
        u_true = self.u0_fn(x_ic)
        return u_pred - u_true

    # ------------------------------------------------------------------
    # ANALYTICAL SOLUTION (for default u0 = sin(πx))
    # ------------------------------------------------------------------
    def analytical_solution(self, x: torch.Tensor,
                             t: torch.Tensor) -> torch.Tensor:
        """
        Exact solution for u0(x) = sin(πx):
            u(x, t) = exp(-α π² t) sin(πx)

        Derivation:
            Assume separation of variables u(x,t) = X(x) T(t).
            X''(x) / X(x) = T'(t) / (α T(t)) = -λ².
            With Dirichlet BCs ⟹ λ_n = nπ, X_n = sin(nπx).
            For u0 = sin(πx) only the n=1 mode is excited:
            T_1(t) = exp(-α π² t).

        Args:
            x : (N, 1)
            t : (N, 1)

        Returns:
            u_exact : (N, 1)
        """
        return torch.exp(-self.alpha * torch.pi ** 2 * t) * torch.sin(torch.pi * x)
