"""
models/fourier_mlp.py
======================
MLP with random Fourier feature (RFF) input encoding.

Mathematical background:
    Standard MLPs with tanh suffer from *spectral bias* (Rahaman et al. 2019):
    they learn low-frequency components first and converge slowly to high-
    frequency modes.  For solutions involving multiple Fourier modes (e.g.,
    u0(x) = sum_n a_n sin(nπx)) this is a significant limitation.

    The Random Fourier Feature mapping (Tancik et al. 2020) lifts the input
    (x, t) ∈ ℝ² into a high-dimensional space:

        γ(v) = [sin(2π B v), cos(2π B v)]

    where B ∈ ℝ^{m×2} is a fixed random matrix with entries drawn from
    N(0, σ²).  The parameter σ controls the frequency scale:
        • Large σ  → network can represent high-frequency features.
        • Small σ  → equivalent to standard MLP (smooth, low-freq).

    After the Fourier embedding the signal is processed by a standard MLP.

Practical recommendation:
    Start with σ ∈ [1, 10] for the heat equation; increase if the initial
    condition has sharp gradients.

Physical connection:
    The heat equation has exact Fourier mode solutions sin(nπx) e^{-α n²π² t}.
    The RFF pre-conditioning aligns the network's internal representation with
    the natural basis of the problem.
"""

import torch
import torch.nn as nn
from typing import List
from .mlp import MLP


class FourierMLP(nn.Module):
    """
    MLP with Random Fourier Feature input encoding.

    Args:
        fourier_dim : m — number of Fourier features (output dim = 2m).
        sigma       : standard deviation for frequency sampling.
        hidden_dims : hidden layer widths for the downstream MLP.
        activation  : activation function.
        input_dim   : raw input dimension (2 for (x, t)).
    """

    def __init__(self,
                 fourier_dim: int = 64,
                 sigma: float = 1.0,
                 hidden_dims: List[int] = None,
                 activation: type = nn.Tanh,
                 input_dim: int = 2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 128, 128]

        self.fourier_dim = fourier_dim
        self.sigma = sigma

        # Fixed random Fourier matrix B ∈ ℝ^{m × input_dim}
        # Registered as a buffer so it moves to GPU with .to(device)
        B = torch.randn(fourier_dim, input_dim) * sigma
        self.register_buffer("B", B)

        # Downstream MLP: input dim = 2 * fourier_dim (sin + cos)
        self.mlp = MLP(
            hidden_dims=hidden_dims,
            activation=activation,
            input_dim=2 * fourier_dim,
            output_dim=1
        )

    def fourier_encode(self, v: torch.Tensor) -> torch.Tensor:
        """
        Apply the Fourier feature mapping γ(v).

        γ(v) = [sin(2π B v), cos(2π B v)]  ∈ ℝ^{2m}

        Args:
            v : (N, input_dim)

        Returns:
            encoded : (N, 2 * fourier_dim)
        """
        proj = 2 * torch.pi * v @ self.B.T      # (N, m)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate u_θ(x, t) with Fourier feature encoding.

        Args:
            x : (N, 1)
            t : (N, 1)

        Returns:
            u : (N, 1)
        """
        inp = torch.cat([x, t], dim=-1)    # (N, 2)
        encoded = self.fourier_encode(inp) # (N, 2m)
        return self.mlp.net(encoded)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
