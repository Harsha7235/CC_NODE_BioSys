"""
Contraction-Constrained Neural Ordinary Differential Equations (CC-NODE)
for Gene Regulatory Network (GRN) System Identification.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneNetworkVectorField(nn.Module):
    def __init__(self, num_genes: int, hidden_dim: int = 64, use_decay_bias: bool = True):
        super().__init__()
        self.num_genes = num_genes
        self.use_decay_bias = use_decay_bias
        self.net = nn.Sequential(
            nn.Linear(num_genes, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_genes),
        )
        self.degradation_raw = nn.Parameter(torch.zeros(num_genes))
        self.input_gain_raw = nn.Parameter(torch.zeros(num_genes))

    @property
    def degradation(self) -> torch.Tensor:
        return F.softplus(self.degradation_raw)

    @property
    def input_gain(self) -> torch.Tensor:
        return F.softplus(self.input_gain_raw)

    def forward(self, t: torch.Tensor | float, x: torch.Tensor) -> torch.Tensor:
        synthesis = self.net(x)
        if self.use_decay_bias:
            return synthesis - self.degradation * x
        return synthesis

    def forward_with_control(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.forward(0.0, x) + self.input_gain * u


class ControlledODEFunc(nn.Module):
    def __init__(
        self,
        vector_field: GeneNetworkVectorField,
        control_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        super().__init__()
        self.vector_field = vector_field
        self.control_fn = control_fn

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dx = self.vector_field(t, x)
        if self.control_fn is not None:
            u = self.control_fn(t)
            dx = dx + self.vector_field.input_gain * u
        return dx


def compute_batch_jacobian(
    model: GeneNetworkVectorField,
    state_batch: torch.Tensor,
) -> torch.Tensor:
    if hasattr(torch, "func") and hasattr(torch.func, "jacrev"):
        def f_single(x_single: torch.Tensor) -> torch.Tensor:
            return model(0.0, x_single.unsqueeze(0)).squeeze(0)

        return torch.func.vmap(torch.func.jacrev(f_single))(state_batch)

    batch_size, num_genes = state_batch.shape
    x = state_batch.requires_grad_(True)
    dx = model(0.0, x)
    jacobians = []
    for b in range(batch_size):
        jac = torch.zeros(num_genes, num_genes, device=x.device, dtype=x.dtype)
        for i in range(num_genes):
            grad_outputs = torch.zeros_like(dx)
            grad_outputs[b, i] = 1.0
            grads = torch.autograd.grad(
                dx, x, grad_outputs=grad_outputs, retain_graph=True, create_graph=True
            )[0]
            jac[i, :] = grads[b, :]
        jacobians.append(jac)
    return torch.stack(jacobians, dim=0)


def compute_contraction_loss(
    model: GeneNetworkVectorField,
    state_batch: torch.Tensor,
    alpha_margin: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if state_batch.ndim == 1:
        state_batch = state_batch.unsqueeze(0)

    jacobians = compute_batch_jacobian(model, state_batch)
    j_sym = 0.5 * (jacobians + jacobians.transpose(-1, -2))
    eigvals = torch.linalg.eigvalsh(j_sym)
    max_eigs = eigvals[:, -1]

    violations = torch.relu(max_eigs + alpha_margin)
    loss_c = torch.mean(violations ** 2)
    return loss_c, torch.max(max_eigs)
