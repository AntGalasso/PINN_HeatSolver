"""
utils/visualization.py
=======================
Plotting utilities for the PINN solution, residuals, energy, and loss history.
All functions save to file (suitable for headless environments) and optionally
display interactively.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, List, Dict


# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 120,
})


def plot_solution_surface(x_vals: np.ndarray,
                          t_vals: np.ndarray,
                          u_pred: np.ndarray,
                          u_exact: Optional[np.ndarray] = None,
                          save_path: str = "solution_surface.png",
                          show: bool = False) -> None:
    """
    Plot the predicted u(x,t) surface and, if provided, the exact solution.

    Args:
        x_vals   : (Nx,) spatial grid
        t_vals   : (Nt,) temporal grid
        u_pred   : (Nx, Nt) predicted solution
        u_exact  : (Nx, Nt) analytical solution (optional)
        save_path: output file path
        show     : whether to call plt.show()

    Physical interpretation:
        The surface plot shows how temperature evolves in space and time.
        Colour indicates temperature magnitude.  We expect the solution to
        decay exponentially toward zero as t → T.
    """
    TT, XX = np.meshgrid(t_vals, x_vals)   # (Nx, Nt) broadcast
    ncols = 2 if u_exact is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5),
                             subplot_kw={"projection": "3d"})
    if ncols == 1:
        axes = [axes]

    for ax, (data, title) in zip(
            axes,
            [(u_pred, "PINN prediction $u_θ(x,t)$"),
             (u_exact, "Analytical $u(x,t)$")][:ncols]):
        surf = ax.plot_surface(XX, TT, data, cmap="inferno",
                               linewidth=0, antialiased=True, alpha=0.9)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
        ax.set_zlabel("$u$")
        ax.set_title(title)
        fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.05)

    fig.suptitle("Heat equation solution: $u_t = \\alpha u_{xx}$", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close()


def plot_solution_heatmap(x_vals: np.ndarray,
                          t_vals: np.ndarray,
                          u_pred: np.ndarray,
                          u_exact: Optional[np.ndarray] = None,
                          residual: Optional[np.ndarray] = None,
                          save_path: str = "solution_heatmap.png",
                          show: bool = False) -> None:
    """
    Heatmap of u(x,t), exact solution (optional), and point-wise error.

    Args:
        x_vals   : (Nx,)
        t_vals   : (Nt,)
        u_pred   : (Nx, Nt)
        u_exact  : (Nx, Nt) optional
        residual : (Nx, Nt) PDE residual optional
        save_path: output file path
        show     : whether to call plt.show()
    """
    panels = [("PINN $u_θ$", u_pred, "inferno")]
    if u_exact is not None:
        panels.append(("Exact $u$", u_exact, "inferno"))
        err = np.abs(u_pred - u_exact)
        panels.append(("|Error|", err, "Reds"))
    if residual is not None:
        panels.append(("|PDE residual|", np.abs(residual), "viridis"))

    ncols = len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    if ncols == 1:
        axes = [axes]

    extent = [t_vals[0], t_vals[-1], x_vals[0], x_vals[-1]]

    for ax, (title, data, cmap) in zip(axes, panels):
        im = ax.imshow(data, extent=extent, origin="lower",
                       aspect="auto", cmap=cmap)
        ax.set_xlabel("$t$")
        ax.set_ylabel("$x$")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("PINN Heat Solver — Solution Comparison", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close()


def plot_energy_decay(t_vals: np.ndarray,
                      E_pred: np.ndarray,
                      E_exact: Optional[np.ndarray] = None,
                      save_path: str = "energy_decay.png",
                      show: bool = False) -> None:
    """
    Plot energy E(t) = (1/2) ∫₀¹ u²(x,t) dx over time.

    Physical meaning:
        For zero Dirichlet BCs the energy must be monotonically decreasing.
        This plot is a quick sanity check.  Comparison with the analytical
        exponential decay verifies that α is captured correctly.

    Args:
        t_vals  : (Nt,)
        E_pred  : (Nt,) energy from PINN
        E_exact : (Nt,) analytical energy (optional)
        save_path, show : output options
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(t_vals, E_pred, "b-", lw=2, label="PINN energy")
    if E_exact is not None:
        ax.semilogy(t_vals, E_exact, "r--", lw=2, label="Exact energy")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$E(t)$ (log scale)")
    ax.set_title("Thermal energy decay: $E(t) = \\frac{1}{2}\\int_0^1 u^2(x,t)\\,dx$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close()


def plot_loss_history(history: List[Dict],
                      save_path: str = "loss_history.png",
                      show: bool = False) -> None:
    """
    Plot the training loss components over epochs.

    Args:
        history  : list of dicts with keys 'loss_total', 'loss_pde',
                   'loss_bc', 'loss_ic', 'epoch', 'phase'
        save_path, show : output options
    """
    epochs = [h["epoch"] for h in history]
    total  = [h["loss_total"] for h in history]
    pde    = [h["loss_pde"]   for h in history]
    bc     = [h["loss_bc"]    for h in history]
    ic     = [h["loss_ic"]    for h in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(epochs, total, "k-",  lw=2,   label="Total loss")
    ax.semilogy(epochs, pde,   "b--", lw=1.5, label="PDE residual")
    ax.semilogy(epochs, bc,    "g:",  lw=1.5, label="BC residual")
    ax.semilogy(epochs, ic,    "r-.", lw=1.5, label="IC residual")

    # Mark phase boundary
    lbfgs_start = next((h["epoch"] for h in history
                        if h.get("phase") == "lbfgs"), None)
    if lbfgs_start is not None:
        ax.axvline(lbfgs_start, color="gray", linestyle="--",
                   alpha=0.6, label="Adam → L-BFGS")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("PINN Training Loss History")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close()


def plot_slices(x_vals: np.ndarray,
                u_pred: np.ndarray,
                u_exact: Optional[np.ndarray] = None,
                t_vals: Optional[np.ndarray] = None,
                t_indices: Optional[List[int]] = None,
                save_path: str = "slices.png",
                show: bool = False) -> None:
    """
    Plot u(x, t*) for several fixed time snapshots t*.

    Args:
        x_vals    : (Nx,)
        u_pred    : (Nx, Nt)
        u_exact   : (Nx, Nt) optional
        t_vals    : (Nt,) — used for labels
        t_indices : list of column indices to plot (default: 5 evenly spaced)
        save_path, show : output options
    """
    Nt = u_pred.shape[1]
    if t_indices is None:
        t_indices = list(np.linspace(0, Nt - 1, 5, dtype=int))

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(t_indices)))

    for idx, c in zip(t_indices, colors):
        label = f"$t={t_vals[idx]:.2f}$" if t_vals is not None else f"t[{idx}]"
        ax.plot(x_vals, u_pred[:, idx], color=c, lw=2, label=label)
        if u_exact is not None:
            ax.plot(x_vals, u_exact[:, idx], color=c, lw=1,
                    linestyle="--", alpha=0.7)

    if u_exact is not None:
        ax.plot([], [], "k--", lw=1, label="Exact (dashed)")

    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x, t^*)$")
    ax.set_title("Temperature profiles at selected times")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close()
