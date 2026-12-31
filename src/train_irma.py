from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from scipy.optimize import root
from torchdiffeq import odeint

from src.control.optimal_reprogramming import solve_sparse_target_discovery
from src.models.cc_node import (
    GeneNetworkVectorField,
    compute_batch_jacobian,
    compute_contraction_loss,
)

IRMA_GENES = ["CBF1", "GAL4", "SWI5", "GAL80", "ASH1"]


def train_model(t_t, y_t, num_genes, use_decay_bias, lambda_c, alpha_margin, epochs, device, label):
    torch.manual_seed(42)
    model = GeneNetworkVectorField(num_genes=num_genes, hidden_dim=48, use_decay_bias=use_decay_bias).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for ep in range(epochs):
        opt.zero_grad()
        pred = odeint(model, y_t[0], t_t, method="dopri5", rtol=1e-4, atol=1e-5)
        loss_mse = torch.mean((pred - y_t) ** 2)
        if lambda_c > 0.0:
            x_samp = y_t.detach() + 0.15 * torch.randn_like(y_t)
            loss_c, max_eig = compute_contraction_loss(model, x_samp, alpha_margin=alpha_margin)
        else:
            with torch.no_grad():
                _, max_eig = compute_contraction_loss(model, y_t.detach(), alpha_margin=alpha_margin)
            loss_c = torch.tensor(0.0, device=device)
        loss = loss_mse + lambda_c * loss_c
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep % 100 == 0 or ep == epochs - 1:
            print(f"[{label}] Epoch {ep:03d} | Total: {loss.item():.5f} | MSE: {loss_mse.item():.5f} | L_c: {loss_c.item():.5f} | max_eig: {max_eig.item():.4f}")
    return model


def eval_stability_ood(model, num_genes, device, n_ic=25, box_max=3.0):
    rng = np.random.default_rng(7)
    ics = torch.tensor(rng.uniform(0.0, box_max, size=(n_ic, num_genes)), dtype=torch.float32, device=device)
    t_eval = torch.linspace(0.0, 10.0, 21, device=device)
    with torch.no_grad():
        traj = odeint(model, ics, t_eval, method="dopri5", rtol=1e-4, atol=1e-5)
    finite_mask = torch.isfinite(traj).all(dim=(0, 2))
    bounded_mask = (traj.abs().amax(dim=(0, 2)) < 50.0) & finite_mask
    grid = torch.tensor(rng.uniform(0.0, box_max, size=(32, num_genes)), dtype=torch.float32, device=device)
    jac = compute_batch_jacobian(model, grid)
    j_sym = 0.5 * (jac + jac.transpose(-1, -2))
    worst_eig = float(torch.linalg.eigvalsh(j_sym).max().item())
    return 100.0 * float(bounded_mask.float().mean().item()), worst_eig


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz_path = Path("data/processed/irma/irma_switch_on_off.npz")
    z = np.load(npz_path, allow_pickle=True)

    N = len(IRMA_GENES)
    t_off = torch.tensor(z["switch_off_time_scaled"], dtype=torch.float32, device=device)
    y_off = torch.tensor(z["switch_off_expr"], dtype=torch.float32, device=device)
    t_on = torch.tensor(z["switch_on_time_scaled"], dtype=torch.float32, device=device)
    y_on = torch.tensor(z["switch_on_expr"], dtype=torch.float32, device=device)
    gt = z["signed_adjacency"]

    print("\n=== IRMA 5-Gene Real Yeast GRN Benchmark ===")
    base = train_model(t_off, y_off, N, False, 0.0, 0.20, 400, device, "IRMA-Baseline")
    cc = train_model(t_off, y_off, N, True, 0.5, 0.20, 400, device, "IRMA-CC-NODE")

    def nrmse(m, t_t, y_t):
        with torch.no_grad():
            p = odeint(m, y_t[0], t_t, method="dopri5", rtol=1e-4, atol=1e-5)
            rmse = torch.sqrt(torch.mean((p - y_t) ** 2)).item()
            return rmse / max(float((y_t.max() - y_t.min()).item()), 1e-6)

    b_tr, b_te = nrmse(base, t_off, y_off), nrmse(base, t_on, y_on)
    c_tr, c_te = nrmse(cc, t_off, y_off), nrmse(cc, t_on, y_on)
    b_rs, b_eig = eval_stability_ood(base, N, device)
    c_rs, c_eig = eval_stability_ood(cc, N, device)

    print("\n================ IRMA BENCHMARK COMPARISON ================")
    print(f"Baseline NODE | Switch-off NRMSE: {b_tr:.4f} | Switch-on Cross NRMSE: {b_te:.4f} | R_stab: {b_rs:.1f}% | max_eig: {b_eig:.4f}")
    print(f"CC-NODE       | Switch-off NRMSE: {c_tr:.4f} | Switch-on Cross NRMSE: {c_te:.4f} | R_stab: {c_rs:.1f}% | max_eig: {c_eig:.4f}")

    def rhs_np(x_np: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return cc(0.0, xt).squeeze(0).cpu().numpy().astype(np.float64)

    x_eq = root(rhs_np, z["switch_off_expr"][-1], method="hybr").x
    A = compute_batch_jacobian(cc, torch.tensor(x_eq, dtype=torch.float32, device=device).unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float64)
    mask = gt != 0
    sign_acc = float(np.mean(np.sign(A[mask]) == np.sign(gt[mask])))
    print(f"IRMA Equilibrium Max Re(eig(A)) = {np.max(np.real(np.linalg.eigvals(A))):.4f} | Signed Edge Agreement = {sign_acc*100:.1f}%")

    x_init_on = z["switch_on_expr"][-1]
    ctrl = solve_sparse_target_discovery(rhs_np, x_init_on, x_eq, t_span=(0.0, 5.0), num_steps=15, gamma_l1=0.15, top_k=2)
    top2 = ctrl["selected_targets"]
    top2_names = [IRMA_GENES[i] for i in top2]
    print(f"IRMA Top-2 Reprogramming Targets (Switch-on -> Off): {top2.tolist()} ({top2_names})")
    print(f"Sparsity Index S_target: {ctrl['sparsity_index']:.2f} | Pruned Terminal Error: {ctrl['terminal_error_pruned']:.4f}")

    B = np.zeros((N, len(top2)), dtype=np.float64)
    for col, idx in enumerate(top2):
        B[idx, col] = 1.0

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    savemat(out_dir / "irma_linear_system.mat", {
        "A": A, "B": B, "C": np.eye(N), "D": np.zeros((N, len(top2))),
        "x_eq": x_eq.reshape(-1, 1), "x_init_on": x_init_on.reshape(-1, 1),
        "top2_indices_1based": (top2 + 1).reshape(1, -1),
        "u_schedule": ctrl["pruned_u"], "t_grid": ctrl["t_grid"],
        "traj_reprogrammed": ctrl["trajectory_pruned"],
        "signed_adjacency": gt, "gene_names": np.array(IRMA_GENES, dtype=object),
    })
    (out_dir / "irma_summary.json").write_text(json.dumps({
        "genes": IRMA_GENES, "baseline_off_nrmse": b_tr, "cc_off_nrmse": c_tr,
        "baseline_on_cross_nrmse": b_te, "cc_on_cross_nrmse": c_te,
        "baseline_r_stab": b_rs, "cc_r_stab": c_rs, "baseline_max_eig": b_eig, "cc_max_eig": c_eig,
        "signed_edge_agreement": sign_acc, "top2_targets": top2_names,
        "sparsity_index": float(ctrl["sparsity_index"]), "terminal_error_pruned": float(ctrl["terminal_error_pruned"]),
    }, indent=2), encoding="utf-8")
    print("Exported IRMA MATLAB workspace -> results\\irma_linear_system.mat")


if __name__ == "__main__":
    main()
