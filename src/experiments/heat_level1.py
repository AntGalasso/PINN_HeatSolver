"""
experiments/heat_level1.py
===========================
Complete end-to-end experiment: solve the 1D Heat Equation with PINNs,
compare with the analytical solution, and produce all plots/metrics.

Problem:
    u_t = α u_xx,    x ∈ [0,1], t ∈ [0,1]
    u(0,t) = u(1,t) = 0           (Dirichlet BCs)
    u(x,0) = sin(πx)              (initial condition)

Exact solution:
    u(x,t) = exp(-α π² t) sin(πx)

Usage:
    python experiments/heat_level1.py [--alpha 0.01] [--epochs 5000] [--device cpu]
"""

import sys
import os
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering

# Make root importable regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pde.heat_equation import HeatEquation
from models.mlp import MLP
from models.fourier_mlp import FourierMLP
from training.collocation import CollocationSampler
from training.loss_builder import LossBuilder
from training.trainer import PINNTrainer
from utils.metrics import l2_error, energy_decay
from utils.visualization import (
    plot_solution_heatmap,
    plot_solution_surface,
    plot_energy_decay,
    plot_loss_history,
    plot_slices,
)


# ── Argument parser ────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="PINN Heat Solver — Level 1 Experiment")
    p.add_argument("--alpha",      type=float, default=0.01,
                   help="Thermal diffusivity α (default: 0.01)")
    p.add_argument("--T",          type=float, default=1.0,
                   help="Final time T (default: 1.0)")
    p.add_argument("--hidden",     type=int,   default=64,
                   help="Width of each hidden layer (default: 64)")
    p.add_argument("--layers",     type=int,   default=4,
                   help="Number of hidden layers (default: 4)")
    p.add_argument("--epochs",     type=int,   default=5000,
                   help="Adam epochs (default: 5000)")
    p.add_argument("--lbfgs",      type=int,   default=300,
                   help="L-BFGS steps (default: 300)")
    p.add_argument("--N_f",        type=int,   default=3000,
                   help="Interior collocation points (default: 3000)")
    p.add_argument("--N_bc",       type=int,   default=300,
                   help="Boundary collocation points (default: 300)")
    p.add_argument("--N_ic",       type=int,   default=300,
                   help="IC collocation points (default: 300)")
    p.add_argument("--model",      type=str,   default="mlp",
                   choices=["mlp", "fourier"],
                   help="Network architecture (default: mlp)")
    p.add_argument("--outdir",     type=str,   default="outputs",
                   help="Output directory (default: outputs)")
    p.add_argument("--device",     type=str,   default="cpu",
                   help="Device: cpu or cuda (default: cpu)")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available()
                          or args.device == "cpu" else "cpu")

    print("=" * 60)
    print("  PINN HeatSolver — Level 1 Experiment")
    print("=" * 60)
    print(f"  α = {args.alpha}   T = {args.T}   device = {device}")
    print(f"  Architecture: {args.model}   "
          f"layers={args.layers} × width={args.hidden}")
    print(f"  Collocation: N_f={args.N_f}, N_bc={args.N_bc}, N_ic={args.N_ic}")
    print()

    # ── 1. PDE definition ──────────────────────────────────────────────────
    pde = HeatEquation(alpha=args.alpha, T=args.T)

    # ── 2. Neural network ──────────────────────────────────────────────────
    hidden_dims = [args.hidden] * args.layers
    if args.model == "fourier":
        model = FourierMLP(fourier_dim=64, sigma=2.0,
                           hidden_dims=hidden_dims).to(device)
    else:
        model = MLP(hidden_dims=hidden_dims).to(device)

    print(f"  Model parameters: {model.count_parameters():,}")
    print()

    # ── 3. Collocation sampler ────────────────────────────────────────────
    sampler = CollocationSampler(x_min=0.0, x_max=1.0,
                                 t_min=0.0, t_max=args.T,
                                 device=device)

    # ── 4. Loss builder ───────────────────────────────────────────────────
    loss_builder = LossBuilder(pde,
                               lambda_pde=1.0,
                               lambda_bc=10.0,
                               lambda_ic=10.0)

    # ── 5. Train ──────────────────────────────────────────────────────────
    trainer = PINNTrainer(model, loss_builder, sampler,
                          N_f=args.N_f,
                          N_bc=args.N_bc,
                          N_ic=args.N_ic,
                          device=device)

    trainer.train(adam_epochs=args.epochs,
                  adam_lr=1e-3,
                  lbfgs_steps=args.lbfgs)

    # ── 6. Evaluate on a grid ─────────────────────────────────────────────
    Nx, Nt = 200, 200
    model.eval()
    with torch.no_grad():
        x_flat, t_flat, xx, tt = sampler.make_eval_grid(Nx, Nt)
        u_pred_flat = model(x_flat, t_flat)
        u_pred_grid = u_pred_flat.reshape(Nx, Nt)
        u_exact_grid = pde.analytical_solution(
            xx.reshape(-1, 1), tt.reshape(-1, 1)
        ).reshape(Nx, Nt)

    x_np  = torch.linspace(0, 1, Nx).numpy()
    t_np  = torch.linspace(0, args.T, Nt).numpy()
    u_pred_np  = u_pred_grid.cpu().numpy()
    u_exact_np = u_exact_grid.cpu().numpy()

    # ── 7. PDE residual on grid ───────────────────────────────────────────
    x_eval = x_flat.detach().requires_grad_(True)
    t_eval = t_flat.detach().requires_grad_(True)
    r_flat = pde.pde_residual(model, x_eval, t_eval)
    r_grid = r_flat.detach().reshape(Nx, Nt).cpu().numpy()

    # ── 8. Metrics ────────────────────────────────────────────────────────
    u_pred_t  = u_pred_grid.cpu()
    u_exact_t = u_exact_grid.cpu()

    abs_err, rel_err = l2_error(u_pred_t, u_exact_t)
    print(f"\n{'─'*50}")
    print(f"  Absolute L² error : {abs_err:.4e}")
    print(f"  Relative L² error : {rel_err:.4e}  ({rel_err*100:.3f}%)")

    # Energy decay
    x_axis = torch.linspace(0, 1, Nx)
    E_pred  = energy_decay(u_pred_t, x_axis).numpy()
    E_exact = energy_decay(u_exact_t, x_axis).numpy()

    # Verify monotone decrease
    monotone = bool(np.all(np.diff(E_pred) <= 0))
    print(f"  Energy monotone?  : {'Yes ✓' if monotone else 'No — check training'}")
    print(f"  E(0)  PINN/Exact  : {E_pred[0]:.4e} / {E_exact[0]:.4e}")
    print(f"  E(T)  PINN/Exact  : {E_pred[-1]:.4e} / {E_exact[-1]:.4e}")
    print(f"{'─'*50}\n")

    # ── 9. Visualisations ─────────────────────────────────────────────────
    pfx = os.path.join(args.outdir, "")

    plot_solution_heatmap(x_np, t_np, u_pred_np, u_exact_np,
                          residual=r_grid,
                          save_path=pfx + "heatmap.png")

    plot_solution_surface(x_np, t_np, u_pred_np, u_exact_np,
                          save_path=pfx + "surface.png")

    plot_energy_decay(t_np, E_pred, E_exact,
                      save_path=pfx + "energy_decay.png")

    plot_loss_history(trainer.history,
                      save_path=pfx + "loss_history.png")

    plot_slices(x_np, u_pred_np, u_exact_np, t_np,
                save_path=pfx + "slices.png")

    print("\nAll plots saved to:", args.outdir)
    print("Experiment complete.")


if __name__ == "__main__":
    main()
