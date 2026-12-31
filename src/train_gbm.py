from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from scipy.optimize import root
from torchdiffeq import odeint

from src.control.optimal_reprogramming import solve_sparse_target_discovery
from src.data.gse57872_loader import load_gse57872_dataset, save_processed_gse57872
from src.models.cc_node import (
    GeneNetworkVectorField,
    compute_batch_jacobian,
    compute_contraction_loss,
)


def train_gbm_model(t_t, y_t, x_stem_t, x_diff_t, N, use_decay_bias, lambda_c, alpha_margin, epochs, device, label):
    torch.manual_seed(42)
    model = GeneNetworkVectorField(num_genes=N, hidden_dim=48, use_decay_bias=use_decay_bias).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = odeint(model, y_t[0], t_t, method="dopri5", rtol=1e-4, atol=1e-5)
        loss_traj = torch.mean((pred - y_t) ** 2)
        f_stem = model(0.0, x_stem_t.unsqueeze(0))
        f_diff = model(0.0, x_diff_t.unsqueeze(0))
        loss_eq = torch.mean(f_stem ** 2) + torch.mean(f_diff ** 2)

        noise_s = torch.randn(12, N, device=device) * 0.35
        noise_d = torch.randn(12, N, device=device) * 0.35
        basin_samples = torch.cat([x_stem_t.unsqueeze(0) + noise_s, x_diff_t.unsqueeze(0) + noise_d], dim=0)
        if lambda_c > 0.0:
            loss_c, worst_eig = compute_contraction_loss(model, basin_samples, alpha_margin=alpha_margin)
        else:
            with torch.no_grad():
                _, worst_eig = compute_contraction_loss(model, basin_samples, alpha_margin=alpha_margin)
            loss_c = torch.tensor(0.0, device=device)

        total_loss = loss_traj + 0.5 * loss_eq + lambda_c * loss_c
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"[{label}] Epoch {epoch:03d} | Total: {total_loss.item():.5f} | TrajMSE: {loss_traj.item():.5f} | EqLoss: {loss_eq.item():.5f} | BasinMaxEig: {worst_eig.item():.4f}")
    return model


def eval_basin_stability(model, x_diff_np, N, device, n_ic=30, radius=0.5):
    rng = np.random.default_rng(7)
    ics = torch.tensor(x_diff_np[None, :] + rng.uniform(-radius, radius, size=(n_ic, N)), dtype=torch.float32, device=device)
    t_eval = torch.linspace(0.0, 10.0, 21, device=device)
    with torch.no_grad():
        traj = odeint(model, ics, t_eval, method="dopri5", rtol=1e-4, atol=1e-5)
    bounded = (traj.abs().amax(dim=(0, 2)) < 50.0) & torch.isfinite(traj).all(dim=(0, 2))
    jac = compute_batch_jacobian(model, ics)
    j_sym = 0.5 * (jac + jac.transpose(-1, -2))
    return 100.0 * float(bounded.float().mean().item()), float(torch.linalg.eigvalsh(j_sym).max().item())


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_gse57872_dataset(num_bins=25, time_scale_max=10.0)
    save_processed_gse57872(ds)
    N = len(ds.genes)
    t_tensor = torch.tensor(ds.time_binned[2:] - ds.time_binned[2], dtype=torch.float32, device=device)
    y_target = torch.tensor(ds.traj_binned[2:], dtype=torch.float32, device=device)
    x_stem_t = torch.tensor(ds.x_stem, dtype=torch.float32, device=device)
    x_diff_t = torch.tensor(ds.x_diff, dtype=torch.float32, device=device)

    print(f"\n=== GSE57872 Glioblastoma ({ds.genes}) Multi-Attractor Reprogramming ===")
    base = train_gbm_model(t_tensor, y_target, x_stem_t, x_diff_t, N, False, 0.0, 0.20, 400, device, "GBM-Baseline")
    model = train_gbm_model(t_tensor, y_target, x_stem_t, x_diff_t, N, True, 0.5, 0.20, 500, device, "GBM-CC-NODE")

    b_rs, b_eig = eval_basin_stability(base, ds.x_diff, N, device)
    c_rs, c_eig = eval_basin_stability(model, ds.x_diff, N, device)
    print("\n================ GBM BENCHMARK COMPARISON ================")
    print(f"Baseline NODE | Basin R_stab: {b_rs:.1f}% | Basin max_eig: {b_eig:.4f}")
    print(f"CC-NODE       | Basin R_stab: {c_rs:.1f}% | Basin max_eig: {c_eig:.4f}")

    def rhs_np(x_np: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return model(0.0, xt).squeeze(0).cpu().numpy().astype(np.float64)

    x_stem_eq = root(rhs_np, ds.x_stem, method="hybr").x
    x_diff_eq = root(rhs_np, ds.x_diff, method="hybr").x
    A_disease = compute_batch_jacobian(model, torch.tensor(x_stem_eq, dtype=torch.float32, device=device).unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float64)
    A_healthy = compute_batch_jacobian(model, torch.tensor(x_diff_eq, dtype=torch.float32, device=device).unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float64)

    print(f"Max Re(eig(A_disease)) = {np.max(np.real(np.linalg.eigvals(A_disease))):.4f}")
    print(f"Max Re(eig(A_healthy)) = {np.max(np.real(np.linalg.eigvals(A_healthy))):.4f}")

    ctrl_res = solve_sparse_target_discovery(rhs_np, x_stem_eq, x_diff_eq, t_span=(0.0, 5.0), num_steps=15, gamma_l1=0.15, top_k=2)
    top2 = ctrl_res["selected_targets"]
    top2_names = [ds.genes[i] for i in top2]
    print(f"Discovered GBM Reprogramming Targets: {top2.tolist()} -> {top2_names}")
    print(f"Sparsity Index S_target: {ctrl_res['sparsity_index']:.2f} | Pruned Terminal Error: {ctrl_res['terminal_error_pruned']:.4f}")

    B_mat = np.zeros((N, len(top2)), dtype=np.float64)
    for col, gidx in enumerate(top2):
        B_mat[gidx, col] = 1.0

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    savemat(out_dir / "gbm_suva5_linear_system.mat", {
        "A": A_healthy, "A_disease": A_disease, "B": B_mat, "C": np.eye(N), "D": np.zeros((N, len(top2))),
        "x_stem": x_stem_eq.reshape(-1, 1), "x_diff": x_diff_eq.reshape(-1, 1),
        "top2_indices_1based": (top2 + 1).reshape(1, -1), "u_schedule": ctrl_res["pruned_u"],
        "t_grid": ctrl_res["t_grid"], "traj_reprogrammed": ctrl_res["trajectory_pruned"],
        "gene_names": np.array(ds.genes, dtype=object),
    })
    (out_dir / "gbm_suva5_summary.json").write_text(json.dumps({
        "genes": ds.genes, "num_single_cells": len(ds.cell_ids),
        "baseline_basin_r_stab": b_rs, "cc_basin_r_stab": c_rs,
        "baseline_basin_max_eig": b_eig, "cc_basin_max_eig": c_eig,
        "top2_targets": top2_names, "sparsity_index": float(ctrl_res["sparsity_index"]),
        "terminal_error_pruned": float(ctrl_res["terminal_error_pruned"]),
        "max_real_pole_disease": float(np.max(np.real(np.linalg.eigvals(A_disease)))),
        "max_real_pole_healthy": float(np.max(np.real(np.linalg.eigvals(A_healthy)))),
    }, indent=2), encoding="utf-8")
    print("Exported GBM MATLAB workspace -> results\\gbm_suva5_linear_system.mat")


if __name__ == "__main__":
    main()
