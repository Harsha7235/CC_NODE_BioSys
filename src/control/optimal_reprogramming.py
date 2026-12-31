from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


def simulate_controlled_grn(
    t_span: Tuple[float, float],
    x0: np.ndarray,
    u_matrix: np.ndarray,
    model_func: Callable[[np.ndarray], np.ndarray],
    input_matrix: Optional[np.ndarray] = None,
    substeps: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    num_inputs, num_steps = u_matrix.shape
    num_genes = len(x0)
    if input_matrix is None:
        if num_inputs != num_genes:
            raise ValueError("input_matrix must be provided when num_inputs != num_genes")
        input_matrix = np.eye(num_genes)

    t0, tf = float(t_span[0]), float(t_span[1])
    dt = (tf - t0) / num_steps
    h = dt / substeps
    t_grid = np.linspace(t0, tf, num_steps + 1)

    x_curr = np.asarray(x0, dtype=np.float64).copy()
    trajectory = [x_curr]

    for k in range(num_steps):
        bu = input_matrix @ u_matrix[:, k]
        for _ in range(substeps):
            k1 = model_func(x_curr) + bu
            k2 = model_func(x_curr + 0.5 * h * k1) + bu
            k3 = model_func(x_curr + 0.5 * h * k2) + bu
            k4 = model_func(x_curr + h * k3) + bu
            x_curr = x_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        trajectory.append(x_curr)

    return t_grid, np.asarray(trajectory, dtype=np.float64)


def solve_sparse_target_discovery(
    model_func: Callable[[np.ndarray], np.ndarray],
    x_initial: np.ndarray,
    x_target: np.ndarray,
    t_span: Tuple[float, float] = (0.0, 5.0),
    num_steps: int = 15,
    gamma_l1: float = 0.15,
    r_energy: float = 0.01,
    q_terminal: float = 20.0,
    u_bounds: Tuple[float, float] = (-3.0, 3.0),
    top_k: int = 2,
    input_matrix: Optional[np.ndarray] = None,
    maxiter: int = 120,
    smooth_eps: float = 1e-6,
) -> Dict[str, object]:
    x_initial = np.asarray(x_initial, dtype=np.float64)
    x_target = np.asarray(x_target, dtype=np.float64)
    num_genes = len(x_initial)
    if input_matrix is None:
        input_matrix = np.eye(num_genes)
    num_inputs = input_matrix.shape[1]
    dt = (t_span[1] - t_span[0]) / num_steps

    # Stage 1: L1-regularized discovery over all N channels
    def obj_stage1(u_flat: np.ndarray) -> float:
        u_mat = u_flat.reshape((num_inputs, num_steps))
        _, traj = simulate_controlled_grn(t_span, x_initial, u_mat, model_func, input_matrix=input_matrix)
        term = q_terminal * float(np.sum((traj[-1] - x_target) ** 2))
        energy = r_energy * dt * float(np.sum(u_mat ** 2))
        l1 = gamma_l1 * dt * float(np.sum(np.sqrt(u_mat ** 2 + smooth_eps)))
        return term + energy + l1

    res1 = minimize(
        obj_stage1,
        np.zeros(num_inputs * num_steps, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[u_bounds] * (num_inputs * num_steps),
        options={"maxiter": maxiter, "ftol": 1e-8},
    )
    u_stage1 = res1.x.reshape((num_inputs, num_steps))
    channel_impact = np.sum(np.abs(u_stage1), axis=1) * dt
    selected_targets = np.argsort(channel_impact)[::-1][:top_k]

    # Stage 2: Re-optimize dosage strictly on the selected top-k master regulators
    B_sub = input_matrix[:, selected_targets]

    def obj_stage2(u_sub_flat: np.ndarray) -> float:
        u_sub = u_sub_flat.reshape((len(selected_targets), num_steps))
        _, traj = simulate_controlled_grn(t_span, x_initial, u_sub, model_func, input_matrix=B_sub)
        term = (2.0 * q_terminal) * float(np.sum((traj[-1] - x_target) ** 2))
        energy = r_energy * dt * float(np.sum(u_sub ** 2))
        return term + energy

    res2 = minimize(
        obj_stage2,
        u_stage1[selected_targets].flatten(),
        method="L-BFGS-B",
        bounds=[u_bounds] * (len(selected_targets) * num_steps),
        options={"maxiter": maxiter, "ftol": 1e-9},
    )
    pruned_u = np.zeros_like(u_stage1)
    pruned_u[selected_targets, :] = res2.x.reshape((len(selected_targets), num_steps))

    t_grid, traj_full = simulate_controlled_grn(t_span, x_initial, u_stage1, model_func, input_matrix=input_matrix)
    _, traj_pruned = simulate_controlled_grn(t_span, x_initial, pruned_u, model_func, input_matrix=input_matrix)

    final_impact = np.sum(np.abs(pruned_u), axis=1) * dt
    active_channels = int(np.sum(final_impact > 1e-3))
    sparsity_index = 1.0 - (active_channels / float(num_inputs))

    return {
        "t_grid": t_grid,
        "optimal_u": u_stage1,
        "pruned_u": pruned_u,
        "trajectory_full": traj_full,
        "trajectory_pruned": traj_pruned,
        "channel_impact": final_impact,
        "selected_targets": selected_targets,
        "sparsity_index": sparsity_index,
        "terminal_error_full": float(np.linalg.norm(traj_full[-1] - x_target)),
        "terminal_error_pruned": float(np.linalg.norm(traj_pruned[-1] - x_target)),
        "optimizer_success": bool(res2.success),
        "optimizer_message": str(res2.message),
    }
