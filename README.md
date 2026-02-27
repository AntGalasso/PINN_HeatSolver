# PINN HeatSolver - https://github.com/AntGalasso/PINN_HeatSolver/

A modular, well-documented PyTorch framework for solving the **1D Heat Equation** using **Physics-Informed Neural Networks (PINNs)**.

---

## The Problem

We seek the temperature field $u(x,t)$ in a 1-D rod of length 1, governed by **Fourier's law of heat conduction**:

$$u_t = \alpha \, u_{xx}, \qquad x \in [0,1],\; t \in [0,T]$$

with:
- **Dirichlet boundary conditions** (rod ends held at zero temperature): $u(0,t) = u(1,t) = 0$
- **Initial condition**: $u(x,0) = u_0(x)$, e.g. $u_0(x) = \sin(\pi x)$

The **thermal diffusivity** $\alpha = k/(\rho c_p)$ controls how quickly heat spreads: large $\alpha$ → fast diffusion, small $\alpha$ → slow diffusion.

### Analytical solution (for $u_0 = \sin(\pi x)$)

$$u(x,t) = e^{-\alpha \pi^2 t} \sin(\pi x)$$

This is the fundamental Fourier mode obtained by separation of variables. The solution decays exponentially to zero as $t \to \infty$.

---

## PINN Approach

Instead of discretising the PDE on a mesh, we parametrise the solution as a neural network $u_\theta(x,t)$ and minimise:

$$\mathcal{L}(\theta) = \lambda_\text{pde}\,\underbrace{\| u_t - \alpha u_{xx} \|^2_{L^2(\Omega)}}_{\text{PDE residual}} + \lambda_\text{bc}\,\underbrace{\| u_\theta|_{\partial\Omega} \|^2}_{\text{BC}} + \lambda_\text{ic}\,\underbrace{\| u_\theta(\cdot,0) - u_0 \|^2}_{\text{IC}}$$

Derivatives $u_t$, $u_{xx}$ are computed exactly via **automatic differentiation** — no finite differences.

---

## Repository Structure

```
PINN_HeatSolver/
├── pde/
│   ├── base_pde.py          # Abstract PDE interface (BasePDE)
│   └── heat_equation.py     # HeatEquation: residual, BC, IC, analytical solution
├── models/
│   ├── mlp.py               # Standard MLP u_θ(x,t) with tanh activations
│   └── fourier_mlp.py       # MLP with Random Fourier Feature encoding
├── training/
│   ├── collocation.py       # Uniform random collocation point sampler
│   ├── loss_builder.py      # Assembles weighted PINN loss
│   └── trainer.py           # Two-phase Adam + L-BFGS training loop
├── experiments/
│   └── heat_level1.py       # Complete end-to-end experiment with plots
├── utils/
│   ├── metrics.py           # L² error, energy decay, pointwise error
│   └── visualization.py     # Surface, heatmap, slices, energy, loss plots
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone / download the repository
cd PINN_HeatSolver

# 2. Install dependencies
pip install -r requirements.txt
# Or manually:
pip install torch>=2.0 numpy matplotlib
```

Python 3.9+ recommended. GPU support is automatic if CUDA is available.

---

## Quick Start

Run the default experiment (α = 0.01, sinusoidal IC):

```bash
python experiments/heat_level1.py
```

This will:
1. Build a 4-layer MLP (width 64, tanh activations)
2. Train with Adam (5000 epochs) then L-BFGS (300 steps)
3. Evaluate on a 200×200 grid
4. Print L² error and energy decay metrics
5. Save 5 plots to `outputs/`

---

## Command-Line Options

```
python experiments/heat_level1.py [OPTIONS]

Options:
  --alpha   float   Thermal diffusivity α        (default: 0.01)
  --T       float   Final time T                 (default: 1.0)
  --hidden  int     Width of hidden layers        (default: 64)
  --layers  int     Number of hidden layers       (default: 4)
  --epochs  int     Adam training epochs          (default: 5000)
  --lbfgs   int     L-BFGS refinement steps       (default: 300)
  --N_f     int     Interior collocation points   (default: 3000)
  --N_bc    int     Boundary collocation points   (default: 300)
  --N_ic    int     IC collocation points         (default: 300)
  --model   str     'mlp' or 'fourier'            (default: mlp)
  --outdir  str     Output directory              (default: outputs)
  --device  str     'cpu' or 'cuda'               (default: cpu)
```

### Examples

```bash
# Fast test run
python experiments/heat_level1.py --epochs 1000 --lbfgs 0

# High accuracy run
python experiments/heat_level1.py --alpha 0.01 --epochs 10000 --lbfgs 500 --N_f 5000

# Use Fourier feature network (better for multi-frequency ICs)
python experiments/heat_level1.py --model fourier --hidden 128 --layers 3

# GPU run
python experiments/heat_level1.py --device cuda

# Different diffusivity
python experiments/heat_level1.py --alpha 0.1 --T 2.0
```

---

## Outputs

All files are saved to `--outdir` (default `outputs/`):

| File | Description |
|------|-------------|
| `heatmap.png`     | Side-by-side heatmaps: PINN prediction, exact solution, absolute error, PDE residual |
| `surface.png`     | 3-D surface plots of predicted and exact $u(x,t)$ |
| `slices.png`      | Temperature profiles $u(x, t^*)$ at 5 time snapshots |
| `energy_decay.png`| Energy $E(t) = \frac{1}{2}\int_0^1 u^2\,dx$ vs time (log scale) |
| `loss_history.png`| Training loss components (PDE, BC, IC) over iterations |

Console output includes:
```
Absolute L² error : 3.2e-04
Relative L² error : 8.7e-04  (0.087%)
Energy monotone?  : Yes ✓
```

---

## Extending to Other PDEs

To add a new PDE (e.g. Burgers' equation):

```python
# pde/burgers.py
from pde.base_pde import BasePDE
import torch

class BurgersEquation(BasePDE):
    def __init__(self, nu=0.01):
        self.nu = nu   # viscosity

    def pde_residual(self, model, x, t):
        u = model(x, t)
        u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
        u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
        return u_t + u * u_x - self.nu * u_xx

    def boundary_residual(self, model, x_bc, t_bc):
        return model(x_bc, t_bc)   # u = 0 on boundaries

    def initial_residual(self, model, x_ic):
        t0 = torch.zeros_like(x_ic)
        return model(x_ic, t0) - (-torch.sin(torch.pi * x_ic))
```

Then drop it into the experiment:
```python
from pde.burgers import BurgersEquation
pde = BurgersEquation(nu=0.01)
# rest of the code is identical
```


---

## Mathematical Notes

### Why tanh?
The solution $u(x,t)$ is $C^\infty$ for $t>0$. `tanh` is smooth and bounded, making it suitable for capturing smooth solutions. It also satisfies the requirements of universal approximation theory.

### Why Adam then L-BFGS?
Adam handles the noisy gradients from re-sampled collocation points efficiently. L-BFGS uses curvature information for fast convergence near the solution but requires a stable (fixed) collocation set.

### Why re-sample collocation points each Adam step?
This acts as stochastic regularisation — the network cannot overfit to a fixed quadrature rule and learns to satisfy the PDE across the entire domain.

### Loss weights
Default: $\lambda_\text{pde}=1$, $\lambda_\text{bc}=\lambda_\text{ic}=10$. Increase BC/IC weights if the network ignores the boundary or initial conditions. Decrease them if training is unstable.

---

## References

- Raissi, M., Perdikaris, P., Karniadakis, G.E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs.* Journal of Computational Physics.
- Tancik, M. et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS.
- Glorot, X., Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.

## Validation & Reporting

To systematically verify the correctness of PINN predictions, a **Validation module** has been added. This module provides:

- **Metrics computation**:
  - Absolute L² error: ||u_PINN - u_exact||_2
  - Relative L² error
  - PDE residual: ||u_t - α u_xx||_2
  - Energy decay: E(t) = 0.5 * ∫ u^2 dx
  - BC/IC satisfaction check

- **Visualizations**:
  - Heatmaps of PINN prediction, exact solution, absolute error
  - 3D surface plots of u(x,t)
  - Slices at selected time points
  - Energy decay plots
  - Loss history plots

- **Report generation**:
  - All metrics and figures saved to `outputs_validation/`
  - Summary of model architecture, hyperparameters, and collocation points
  - PDF or Markdown report with L² error, energy comparison, and plots

**Example command**:

```bash
python experiments/heat_validation.py --model mlp --alpha 0.01 --epochs 5000 --device cpu --outdir outputs_validation
