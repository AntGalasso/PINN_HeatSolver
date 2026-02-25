"""
training/collocation.py
========================
Collocation point samplers for the PINN training loop.

Mathematical motivation:
    PINNs minimise the L²-norm of the PDE residual.  Numerically this integral
    is approximated by a Monte Carlo (or quasi-Monte Carlo) sum over N
    collocation points {(x_i, t_i)}:

        ‖r‖²_{L²(Ω)} ≈ |Ω| / N  ∑_i r(x_i, t_i)²

    Sampling strategies:
        • Uniform random (default): unbiased, easy to implement.
        • Latin Hypercube Sampling (LHS): stratified sampling that provides
          better coverage in high dimensions (implemented optionally).
        • Adaptive sampling: concentrate points where |r(x,t)| is large
          (not implemented here; can be added as extension).

    Boundary and initial condition points are sampled on the respective
    lower-dimensional manifolds.

Physical note:
    The choice of collocation distribution can significantly affect convergence.
    For the heat equation, early time steps (small t) often have large
    gradients; enriching the sample near t=0 can accelerate training.
"""

import torch
from typing import Tuple, Optional


class CollocationSampler:
    """
    Generates collocation points for interior, boundary, and initial conditions.

    Args:
        x_min, x_max : spatial domain bounds (default: 0, 1)
        t_min, t_max : temporal domain bounds (default: 0, T)
        device       : torch device
    """

    def __init__(self,
                 x_min: float = 0.0,
                 x_max: float = 1.0,
                 t_min: float = 0.0,
                 t_max: float = 1.0,
                 device: torch.device = torch.device("cpu")):
        self.x_min = x_min
        self.x_max = x_max
        self.t_min = t_min
        self.t_max = t_max
        self.device = device

    # ------------------------------------------------------------------
    # INTERIOR COLLOCATION POINTS
    # ------------------------------------------------------------------
    def sample_interior(self, N: int,
                        requires_grad: bool = True
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample N points uniformly at random in Ω × (0, T].

        Args:
            N             : number of collocation points
            requires_grad : set True so autograd can compute u_t, u_xx

        Returns:
            x : (N, 1), t : (N, 1) — requires_grad=True

        Numerical note:
            Uniform sampling is an unbiased estimator for the L² residual
            integral.  For smoother solutions, quasi-random (Sobol) sequences
            can reduce the variance of the MC approximation.
        """
        x = (torch.rand(N, 1, device=self.device)
             * (self.x_max - self.x_min) + self.x_min)
        t = (torch.rand(N, 1, device=self.device)
             * (self.t_max - self.t_min) + self.t_min)

        if requires_grad:
            x.requires_grad_(True)
            t.requires_grad_(True)

        return x, t

    # ------------------------------------------------------------------
    # BOUNDARY COLLOCATION POINTS
    # ------------------------------------------------------------------
    def sample_boundary(self, N: int
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample N/2 points on x=x_min and N/2 on x=x_max, with t ∈ [0, T].

        Physical meaning:
            These points correspond to the rod's left (x=0) and right (x=1)
            ends.  The BC residual penalises non-zero temperature at the ends.

        Args:
            N : total number of boundary points

        Returns:
            x_bc : (N, 1), t_bc : (N, 1)
        """
        half = N // 2
        t_left = (torch.rand(half, 1, device=self.device)
                  * (self.t_max - self.t_min) + self.t_min)
        t_right = (torch.rand(N - half, 1, device=self.device)
                   * (self.t_max - self.t_min) + self.t_min)

        x_left  = torch.full((half, 1), self.x_min, device=self.device)
        x_right = torch.full((N - half, 1), self.x_max, device=self.device)

        x_bc = torch.cat([x_left, x_right], dim=0)
        t_bc = torch.cat([t_left, t_right], dim=0)

        return x_bc, t_bc

    # ------------------------------------------------------------------
    # INITIAL CONDITION COLLOCATION POINTS
    # ------------------------------------------------------------------
    def sample_initial(self, N: int) -> torch.Tensor:
        """
        Sample N points in [x_min, x_max] at t = 0.

        Physical meaning:
            These points enforce the initial temperature distribution u0(x).

        Args:
            N : number of initial condition points

        Returns:
            x_ic : (N, 1)
        """
        x_ic = (torch.rand(N, 1, device=self.device)
                * (self.x_max - self.x_min) + self.x_min)
        return x_ic

    # ------------------------------------------------------------------
    # EVALUATION GRID
    # ------------------------------------------------------------------
    def make_eval_grid(self, Nx: int = 100,
                       Nt: int = 100
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build a regular (Nx × Nt) meshgrid for evaluation and plotting.

        Args:
            Nx, Nt : grid resolution

        Returns:
            x_flat : (Nx*Nt, 1), t_flat : (Nx*Nt, 1)
        """
        xs = torch.linspace(self.x_min, self.x_max, Nx, device=self.device)
        ts = torch.linspace(self.t_min, self.t_max, Nt, device=self.device)
        xx, tt = torch.meshgrid(xs, ts, indexing="ij")   # (Nx, Nt)
        x_flat = xx.reshape(-1, 1)
        t_flat = tt.reshape(-1, 1)
        return x_flat, t_flat, xx, tt
