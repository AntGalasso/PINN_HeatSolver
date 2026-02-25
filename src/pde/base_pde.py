"""
pde/base_pde.py
================
Abstract interface for Physics-Informed PDE problems.

Mathematical motivation:
    A PDE in strong form is:
        L[u](x, t) = f(x, t),   (x, t) ∈ Ω × (0, T]
    with boundary conditions B[u] = g on ∂Ω and initial condition u(x,0) = u0(x).

    In the PINN framework we replace u with a neural network u_θ and minimise
    the residual in the L² sense:
        R(θ) = ‖L[u_θ] - f‖²_{L²(Ω)} + ‖B[u_θ] - g‖²_{L²(∂Ω)} + ‖u_θ(·,0) - u0‖²_{L²(Ω)}

    This abstract class enforces that every concrete PDE must expose the three
    residual terms so that the generic LossBuilder can assemble R(θ).

Design principle:
    Keeping the PDE separate from the model and the training loop follows the
    principle of *separation of concerns*: you can swap the heat equation for
    Burgers' equation without touching the trainer or the loss builder.
"""

from abc import ABC, abstractmethod
import torch


class BasePDE(ABC):
    """
    Abstract base class for all PDE problems solved with PINNs.

    Subclasses must implement:
        - pde_residual   : strong-form PDE residual at interior collocation pts
        - boundary_residual : boundary condition residual
        - initial_residual  : initial condition residual
    """

    @abstractmethod
    def pde_residual(self, model: torch.nn.Module,
                     x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute the PDE residual r(x,t) = L[u_θ](x,t) - f(x,t) at interior
        collocation points.

        Args:
            model : neural network u_θ(x, t)
            x     : spatial coordinates, shape (N, 1), requires_grad=True
            t     : temporal coordinates, shape (N, 1), requires_grad=True

        Returns:
            residual tensor of shape (N, 1)

        Physical interpretation:
            The residual measures how far the network output is from satisfying
            the governing equation at the chosen interior points.  A perfect
            solution would give residual = 0 everywhere.
        """

    @abstractmethod
    def boundary_residual(self, model: torch.nn.Module,
                          x_bc: torch.Tensor,
                          t_bc: torch.Tensor) -> torch.Tensor:
        """
        Compute the boundary-condition residual at boundary collocation points.

        Args:
            model : neural network u_θ(x, t)
            x_bc  : boundary x-coordinates, shape (N_bc, 1)
            t_bc  : boundary t-coordinates, shape (N_bc, 1)

        Returns:
            residual tensor of shape (N_bc, 1)
        """

    @abstractmethod
    def initial_residual(self, model: torch.nn.Module,
                         x_ic: torch.Tensor) -> torch.Tensor:
        """
        Compute the initial-condition residual at t = 0.

        Args:
            model : neural network u_θ(x, t)
            x_ic  : spatial coordinates at t=0, shape (N_ic, 1)

        Returns:
            residual tensor of shape (N_ic, 1)
        """
