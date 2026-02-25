"""
training/loss_builder.py
=========================
Assembles the total PINN loss from the three residual components.

Mathematical formulation:
    The total loss is a weighted sum of three L² residuals:

        L(θ) = λ_pde  ‖r_pde‖²_{L²(Ω)}
             + λ_bc   ‖r_bc‖²_{L²(∂Ω)}
             + λ_ic   ‖r_ic‖²_{L²(Ω,t=0)}

    where each squared L²-norm is approximated by the mean squared error
    (MSE) over the respective collocation sets:

        ‖r‖² ≈ (1/N) ∑_i r_i²

    The weights λ_pde, λ_bc, λ_ic are hyperparameters that balance the
    three constraints.  In practice, λ_bc and λ_ic are often set ≥ λ_pde
    because hard constraints (BCs and ICs) should be satisfied precisely.

Connection to weak form:
    The MSE loss is equivalent to minimising a quadrature approximation of the
    L² residual, which is the strong form of the PDE.  Unlike Galerkin
    methods, we do not integrate by parts (no test functions), so the PINN
    approach enforces the *strong form* at discrete collocation points.

Note on gradient computation:
    The PDE residual r_pde involves second-order derivatives of u_θ via
    autograd; these create a second computation graph.  Calling
    loss.backward() computes ∂L/∂θ correctly because create_graph=True was
    set when computing u_xx.

Weight sensitivity:
    For stiff problems (small α or long T) the IC and BC weights may need to
    be increased significantly (e.g., 10× or 100×) to prevent the network
    from ignoring them in favour of reducing the PDE residual.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
from pde.base_pde import BasePDE


class LossBuilder:
    """
    Builds the total PINN loss L(θ) = λ_pde MSE(r_pde) + λ_bc MSE(r_bc) + λ_ic MSE(r_ic).

    Args:
        pde     : a BasePDE instance defining the three residual functions.
        lambda_pde : weight for the PDE residual term.
        lambda_bc  : weight for the boundary condition term.
        lambda_ic  : weight for the initial condition term.
    """

    def __init__(self,
                 pde: BasePDE,
                 lambda_pde: float = 1.0,
                 lambda_bc: float = 10.0,
                 lambda_ic: float = 10.0):
        self.pde = pde
        self.lambda_pde = lambda_pde
        self.lambda_bc = lambda_bc
        self.lambda_ic = lambda_ic

    def compute(self,
                model: nn.Module,
                x_f: torch.Tensor, t_f: torch.Tensor,
                x_bc: torch.Tensor, t_bc: torch.Tensor,
                x_ic: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the total loss and its individual components.

        Args:
            model  : neural network u_θ
            x_f    : (N_f, 1) interior x-collocation points (requires_grad=True)
            t_f    : (N_f, 1) interior t-collocation points (requires_grad=True)
            x_bc   : (N_bc, 1) boundary x-coords
            t_bc   : (N_bc, 1) boundary t-coords
            x_ic   : (N_ic, 1) initial condition x-coords

        Returns:
            total_loss : scalar tensor — differentiable w.r.t. θ
            losses_dict : dict with individual loss values (for logging)
        """
        # --- PDE residual loss ---
        r_pde = self.pde.pde_residual(model, x_f, t_f)    # (N_f, 1)
        loss_pde = torch.mean(r_pde ** 2)

        # --- Boundary condition loss ---
        r_bc = self.pde.boundary_residual(model, x_bc, t_bc)   # (N_bc, 1)
        loss_bc = torch.mean(r_bc ** 2)

        # --- Initial condition loss ---
        r_ic = self.pde.initial_residual(model, x_ic)     # (N_ic, 1)
        loss_ic = torch.mean(r_ic ** 2)

        # --- Total weighted loss ---
        total = (self.lambda_pde * loss_pde
                 + self.lambda_bc * loss_bc
                 + self.lambda_ic * loss_ic)

        losses_dict = {
            "loss_pde": loss_pde.item(),
            "loss_bc":  loss_bc.item(),
            "loss_ic":  loss_ic.item(),
            "loss_total": total.item(),
        }

        return total, losses_dict
