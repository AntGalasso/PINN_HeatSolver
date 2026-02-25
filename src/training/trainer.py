"""
training/trainer.py
====================
Generic PINN training loop.

Optimisation strategy:
    PINNs are typically trained in two phases:
        1. Adam (adaptive gradient method): fast initial convergence.
        2. L-BFGS (quasi-Newton): high-accuracy refinement near the minimum.

    Justification:
        Adam handles the stochastic nature of collocation re-sampling well
        (each mini-batch = new random points).  L-BFGS uses the full gradient
        and approximate Hessian information, giving super-linear convergence
        near the optimum but requires evaluating the loss multiple times per
        step.  This two-phase strategy is standard in PINN literature
        (Raissi et al. 2019).

    Collocation re-sampling:
        At each iteration new collocation points are drawn.  This acts as a
        form of data augmentation that discourages over-fitting to a fixed
        quadrature rule and improves generalisation across the domain.

Numerical note:
    For L-BFGS the closure function is essential: PyTorch's L-BFGS
    implementation requires a callable that recomputes the loss and calls
    .backward() — it calls this closure multiple times per step for line
    search.
"""

import time
import torch
import torch.nn as nn
from typing import Dict, List, Optional

from .loss_builder import LossBuilder
from .collocation import CollocationSampler


class PINNTrainer:
    """
    Trains a PINN model by minimising the composite loss.

    Args:
        model     : neural network u_θ
        pde_loss  : LossBuilder instance
        sampler   : CollocationSampler instance
        N_f       : number of interior collocation points per iteration
        N_bc      : number of boundary collocation points per iteration
        N_ic      : number of IC collocation points per iteration
        device    : torch device
    """

    def __init__(self,
                 model: nn.Module,
                 pde_loss: LossBuilder,
                 sampler: CollocationSampler,
                 N_f: int = 2000,
                 N_bc: int = 200,
                 N_ic: int = 200,
                 device: torch.device = torch.device("cpu")):
        self.model = model.to(device)
        self.pde_loss = pde_loss
        self.sampler = sampler
        self.N_f = N_f
        self.N_bc = N_bc
        self.N_ic = N_ic
        self.device = device

        self.history: List[Dict] = []   # stores per-iteration loss info

    # ------------------------------------------------------------------
    # PHASE 1: ADAM
    # ------------------------------------------------------------------
    def train_adam(self, n_epochs: int = 5000,
                   lr: float = 1e-3,
                   print_every: int = 500) -> None:
        """
        Train with Adam optimiser.

        Args:
            n_epochs   : number of gradient steps
            lr         : learning rate (default 1e-3; reduce if unstable)
            print_every: log frequency

        Mathematical note:
            Adam maintains per-parameter learning rates via first and second
            moment estimates.  It is scale-invariant, which helps when the
            PDE, BC, and IC residuals have different magnitudes.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        print(f"--- Adam phase: {n_epochs} epochs ---")
        t0 = time.time()

        for epoch in range(1, n_epochs + 1):
            self.model.train()
            optimizer.zero_grad()

            # Fresh collocation points each iteration
            x_f, t_f = self.sampler.sample_interior(self.N_f)
            x_bc, t_bc = self.sampler.sample_boundary(self.N_bc)
            x_ic = self.sampler.sample_initial(self.N_ic)

            loss, info = self.pde_loss.compute(
                self.model, x_f, t_f, x_bc, t_bc, x_ic
            )

            loss.backward()
            optimizer.step()

            info["epoch"] = epoch
            info["phase"] = "adam"
            self.history.append(info)

            if epoch % print_every == 0 or epoch == 1:
                elapsed = time.time() - t0
                print(f"  Epoch {epoch:5d} | "
                      f"Total={info['loss_total']:.4e} | "
                      f"PDE={info['loss_pde']:.4e} | "
                      f"BC={info['loss_bc']:.4e} | "
                      f"IC={info['loss_ic']:.4e} | "
                      f"Time={elapsed:.1f}s")

        print(f"Adam phase complete.  Final loss: {self.history[-1]['loss_total']:.4e}\n")

    # ------------------------------------------------------------------
    # PHASE 2: L-BFGS
    # ------------------------------------------------------------------
    def train_lbfgs(self, n_steps: int = 500,
                    lr: float = 1.0,
                    print_every: int = 50) -> None:
        """
        Refine with L-BFGS optimiser.

        Args:
            n_steps    : maximum number of L-BFGS iterations
            lr         : step size (default 1.0 for L-BFGS)
            print_every: log frequency

        Mathematical note:
            L-BFGS approximates the inverse Hessian using a limited-memory
            quasi-Newton update.  It exploits curvature information to take
            larger, more directed steps than Adam near the minimum.  The
            closure is called multiple times per step (line search).
        """
        # Fix a single batch of collocation points for L-BFGS
        # (L-BFGS is deterministic; re-sampling per closure-call is unstable)
        x_f, t_f   = self.sampler.sample_interior(self.N_f)
        x_bc, t_bc = self.sampler.sample_boundary(self.N_bc)
        x_ic       = self.sampler.sample_initial(self.N_ic)

        optimizer = torch.optim.LBFGS(
            self.model.parameters(),
            lr=lr,
            max_iter=20,
            history_size=50,
            line_search_fn="strong_wolfe"
        )

        print(f"--- L-BFGS phase: up to {n_steps} steps ---")
        step = [0]

        def closure():
            optimizer.zero_grad()
            loss, info = self.pde_loss.compute(
                self.model, x_f, t_f, x_bc, t_bc, x_ic
            )
            loss.backward()
            info["epoch"] = step[0]
            info["phase"] = "lbfgs"
            self.history.append(info)
            return loss

        for _ in range(n_steps):
            step[0] += 1
            optimizer.step(closure)

            if step[0] % print_every == 0:
                info = self.history[-1]
                print(f"  Step {step[0]:4d} | "
                      f"Total={info['loss_total']:.4e} | "
                      f"PDE={info['loss_pde']:.4e}")

        print(f"L-BFGS phase complete.  Final loss: {self.history[-1]['loss_total']:.4e}\n")

    # ------------------------------------------------------------------
    # FULL TRAINING PIPELINE
    # ------------------------------------------------------------------
    def train(self,
              adam_epochs: int = 5000,
              adam_lr: float = 1e-3,
              lbfgs_steps: int = 500,
              lbfgs_lr: float = 1.0) -> None:
        """
        Run the two-phase Adam → L-BFGS training pipeline.

        Args:
            adam_epochs  : number of Adam epochs
            adam_lr      : Adam learning rate
            lbfgs_steps  : number of L-BFGS steps
            lbfgs_lr     : L-BFGS step size
        """
        self.train_adam(n_epochs=adam_epochs, lr=adam_lr)
        if lbfgs_steps > 0:
            self.train_lbfgs(n_steps=lbfgs_steps, lr=lbfgs_lr)
