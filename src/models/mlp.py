"""
models/mlp.py
==============
Standard Multi-Layer Perceptron (MLP) parametrising the solution u_θ(x, t).

Mathematical motivation:
    By the universal approximation theorem (Cybenko 1989; Hornik 1991), a
    feed-forward network with at least one hidden layer and a non-polynomial
    activation can approximate any continuous function on a compact domain to
    arbitrary accuracy.  For PINNs we need u_θ to be at least C² so that
    u_t and u_xx exist; tanh ∈ C^∞ satisfies this requirement.

Architecture choice:
    Input  : (x, t) ∈ ℝ²
    Hidden : L layers of width W with tanh activation
    Output : scalar u ∈ ℝ¹

Why tanh?
    • Smooth (infinitely differentiable) — required for computing u_t, u_xx
      via autograd without losing gradient information.
    • Saturates at ±1 — acts as a natural regulariser preventing blow-up.
    • Alternative: sin (Siren network) — good for high-frequency solutions but
      more sensitive to initialisation.

Weight initialisation:
    Xavier (Glorot) uniform initialisation keeps gradient magnitudes stable
    across layers:  Var[w] = 2 / (fan_in + fan_out).
    For tanh the recommended gain is 5/3, giving
    std = (5/3) * sqrt(2 / (fan_in + fan_out)).

Numerical note:
    The network is evaluated at collocation points (x_i, t_i); gradients with
    respect to these inputs are computed with create_graph=True so that
    second-order derivatives (u_xx) are available for the loss.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class MLP(nn.Module):
    """
    Feed-forward MLP u_θ : ℝ² → ℝ parametrising the heat equation solution.

    Args:
        hidden_dims : list of integers, widths of hidden layers.
                      Default: [64, 64, 64] (3 layers of width 64).
        activation  : activation function class (default: nn.Tanh).
        input_dim   : number of input features (default: 2 for (x, t)).
        output_dim  : number of output features (default: 1 for scalar u).
    """

    def __init__(self,
                 hidden_dims: List[int] = None,
                 activation: type = nn.Tanh,
                 input_dim: int = 2,
                 output_dim: int = 1):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64, 64, 64]

        # Build layer list
        dims = [input_dim] + hidden_dims + [output_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:            # no activation after final layer
                layers.append(activation())

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        """
        Xavier (Glorot) uniform initialisation for all Linear layers.

        Justification:
            Designed so that the variance of the input signal is preserved
            through each layer, avoiding vanishing/exploding gradients during
            early training.  Gain = 5/3 is recommended for tanh.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=5 / 3)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate u_θ(x, t).

        Args:
            x : (N, 1) spatial coordinates
            t : (N, 1) temporal coordinates

        Returns:
            u : (N, 1) predicted temperature
        """
        inp = torch.cat([x, t], dim=-1)   # shape (N, 2)
        return self.net(inp)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
