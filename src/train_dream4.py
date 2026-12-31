from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.io import savemat
from scipy.optimize import root
from torchdiffeq import odeint

from src.control.optimal_reprogramming import solve_sparse_target_discovery
from src.data.dream4_loader import Dream4Dataset, load_dream4_network, save_processed_dream4
from src.models.cc_node import (
    ControlledODEFunc,
    GeneNetworkVectorField,
    compute_batch_jacobian,
    compute_contraction_loss,
)


def rollout_dream4_batch(
    model: GeneNetworkVectorField,
    x0_batch: torch.Tensor,
    p_batch: torch.Tensor,
    time_scaled: torch.Tensor,
    mid_idx: int,
    method: str = "dopri5",
) -> torch.Tensor:
    t_forced = time_scaled[: mid_idx + 1]
    t_free = time_scaled[mid_idx:]

    forced_fn = ControlledODEFunc(model, control_fn=lambda _t: p_batch)
    free_fn = ControlledODEFunc(model, control_fn=None)

    pred_forced = odeint(forced_fn, x0_batch, t_forced, method=method, rtol=1e-4, atol=1e-5)
    x_mid = pred_forced[-1]
    pred_free = odeint(free_fn, x_mid, t_free, method=method, rtol=1e-4, atol=1e-5)

    full = torch.cat([pred_forced, pred_free[1:]], dim=0)
    return full.transpose(0, 1)


def compute_nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    denom = float(np.std(target)) + 1e-8
    return rmse / denom


def evaluate_stability(
    model: GeneNetworkVectorField,
    num_samples: int = 40,
    ood_high: float = 3.0,
    horizon: float = 25.0,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    x_samples = torch.tensor(
        rng.uniform(0.0, ood_high, size=(num_samples, model.num_genes)),
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        t_eval = torch.tensor([0.0, horizon], dtype=torch.float32, device=device)
        traj_end = odeint(model, x_samples, t_eval, method="dopri5", rtol=1e-4, atol=1e-5)[-1]
        dx_end = model(0.0, traj_end)

        finite_mask = torch.isfinite(traj_end).all(dim=1)
        bounded_mask = (traj_end.abs().max(dim=1).values < 5.0)
        settled_mask = (torch.linalg.norm(dx_end, dim=1) < 5e-2)
        stable_mask = finite_mask & bounded_mask & settled_mask
        r_stab = float(stable_mask.float().mean().item()) * 100.0

    jac = compute_batch_jacobian(model, x_samples)
    j_sym = 0.5 * (jac + jac.transpose(-1, -2))
    with torch.no_grad():
        max_eig = float(torch.linalg.eigvalsh(j_sym)[:, -1].max().item())

    return {"r_stab_pct": r_stab, "max_sym_eig": max_eig}


def train_single_model(
    dataset: Dream4Dataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    lambda_c: float,
    use_decay_bias: bool,
    alpha_margin: float = 0.25,
    epochs: int = 400,
    lr: float = 3e-3,
    hidden_dim: int = 64,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[GeneNetworkVectorField, Dict[str, float]]:
    torch.manual_seed(seed)
    N = dataset.trajectories.shape[-1]
    model = GeneNetworkVectorField(
        num_genes=N, hidden_dim=hidden_dim, use_decay_bias=use_decay_bias
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t_scaled = torch.tensor(dataset.time_scaled, dtype=torch.float32, device=device)
    traj_all = torch.tensor(dataset.trajectories, dtype=torch.float32, device=device)
    pert_all = torch.tensor(dataset.perturbations, dtype=torch.float32, device=device)

    mid_idx = int(np.searchsorted(dataset.time_raw, 500.0))
    x0_train = traj_all[train_idx, 0, :]
    p_train = pert_all[train_idx, :]
    y_train = traj_all[train_idx]

    x0_test = traj_all[test_idx, 0, :]
    p_test = pert_all[test_idx, :]
    y_test = traj_all[test_idx].cpu().numpy()

    tag = "CC-NODE" if lambda_c > 0 else "Unconstrained-NODE"
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred_train = rollout_dream4_batch(model, x0_train, p_train, t_scaled, mid_idx)
        loss_data = torch.mean((pred_train - y_train) ** 2)

        if lambda_c > 0.0:
            state_samples = pred_train.reshape(-1, N)[::4]
            rand_domain = torch.rand(24, N, device=device) * 3.0
            collocation = torch.cat([state_samples, rand_domain], dim=0)
            loss_c, worst_eig = compute_contraction_loss(
                model, collocation, alpha_margin=alpha_margin
            )
            total_loss = loss_data + lambda_c * loss_c
        else:
            loss_c = torch.tensor(0.0, device=device)
            with torch.no_grad():
                jac = compute_batch_jacobian(model, pred_train.reshape(-1, N)[::8])
                j_sym = 0.5 * (jac + jac.transpose(-1, -2))
                worst_eig = torch.linalg.eigvalsh(j_sym)[:, -1].max()
            total_loss = loss_data

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if epoch % 100 == 0 or epoch == epochs - 1:
            print(
                f"[{tag}] Epoch {epoch:03d} | Total: {total_loss.item():.5f} | "
                f"MSE: {loss_data.item():.5f} | L_c: {loss_c.item():.5f} | "
                f"max_eig: {worst_eig.item():.4f}"
            )

    with torch.no_grad():
        pred_train_np = rollout_dream4_batch(model, x0_train, p_train, t_scaled, mid_idx).cpu().numpy()
        pred_test_np = rollout_dream4_batch(model, x0_test, p_test, t_scaled, mid_idx).cpu().numpy()

    stab = evaluate_stability(model, device=device)
    metrics = {
        "train_nrmse": compute_nrmse(pred_train_np, y_train.cpu().numpy()),
        "test_nrmse": compute_nrmse(pred_test_np, y_test),
        "r_stab_pct": stab["r_stab_pct"],
        "max_sym_eig": stab["max_sym_eig"],
    }
    return model, metrics


def find_equilibrium_and_linearize(
    model: GeneNetworkVectorField,
    x_guess: np.ndarray,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    def rhs_np(x_np: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return model(0.0, xt).squeeze(0).cpu().numpy().astype(np.float64)

    with torch.no_grad():
        x_init_t = torch.tensor(x_guess, dtype=torch.float32, device=device).unsqueeze(0)
        t_settle = torch.tensor([0.0, 20.0], dtype=torch.float32, device=device)
        x_settled = odeint(model, x_init_t, t_settle, method="dopri5")[-1].squeeze(0).cpu().numpy()

    sol = root(rhs_np, x_settled, method="hybr")
    x_star = sol.x if sol.success else x_settled

    x_star_t = torch.tensor(x_star, dtype=torch.float32, device=device).unsqueeze(0)
    A_t = compute_batch_jacobian(model, x_star_t).squeeze(0)
    A_np = A_t.detach().cpu().numpy().astype(np.float64)
    return x_star, A_np


def run_network(
    net_id: int,
    variant: str,
    epochs: int,
    lambda_c: float,
    alpha_margin: float,
    raw_dir: str,
    out_dir: str,
    device: torch.device,
) -> Dict[str, object]:
    dataset = load_dream4_network(net_id, raw_dir=raw_dir, variant=variant)
    processed_path = save_processed_dream4(dataset)
    print(f"\n=== DREAM4 Size 10 Network {net_id} ({variant}) -> {processed_path} ===")

    E = dataset.trajectories.shape[0]
    train_idx = np.arange(E - 1)
    test_idx = np.array([E - 1])

    print("--- Baseline: Pure Black-Box Neural ODE (use_decay_bias=False, lambda_c=0.0) ---")
    _, base_metrics = train_single_model(
        dataset, train_idx, test_idx, lambda_c=0.0, use_decay_bias=False, epochs=epochs, device=device
    )

    print(f"--- Proposed: CC-NODE (use_decay_bias=True, lambda_c={lambda_c}, alpha={alpha_margin}) ---")
    cc_model, cc_metrics = train_single_model(
        dataset, train_idx, test_idx, lambda_c=lambda_c, use_decay_bias=True,
        alpha_margin=alpha_margin, epochs=epochs, device=device
    )

    print("\n================ BENCHMARK COMPARISON ================")
    print(f"Baseline NODE | Train NRMSE: {base_metrics['train_nrmse']:.4f} | Test NRMSE: {base_metrics['test_nrmse']:.4f} | R_stab: {base_metrics['r_stab_pct']:.1f}% | max_eig(J_sym): {base_metrics['max_sym_eig']:.4f}")
    print(f"CC-NODE       | Train NRMSE: {cc_metrics['train_nrmse']:.4f} | Test NRMSE: {cc_metrics['test_nrmse']:.4f} | R_stab: {cc_metrics['r_stab_pct']:.1f}% | max_eig(J_sym): {cc_metrics['max_sym_eig']:.4f}")

    x_star, A_mat = find_equilibrium_and_linearize(cc_model, dataset.wildtype, device=device)
    eig_A = np.linalg.eigvals(A_mat)
    print(f"Equilibrium found. Max Re(eig(A)) = {np.max(np.real(eig_A)):.4f}")

    x_target_pheno = dataset.ts_steadystates[0]

    def cc_rhs_np(x_np: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return cc_model(0.0, xt).squeeze(0).cpu().numpy().astype(np.float64)

    ctrl_res = solve_sparse_target_discovery(
        cc_rhs_np, x_star, x_target_pheno, t_span=(0.0, 3.0), num_steps=15, gamma_l1=0.05, top_k=2
    )
    top2 = ctrl_res["selected_targets"]
    top2_names = [dataset.gene_names[i] for i in top2]
    print(f"Top-2 Reprogramming Targets: {top2.tolist()} ({top2_names})")
    print(f"Sparsity Index S_target: {ctrl_res['sparsity_index']:.2f} | Pruned Terminal Error: {ctrl_res['terminal_error_pruned']:.4f}")

    N = len(dataset.gene_names)
    B_mat = np.zeros((N, len(top2)), dtype=np.float64)
    for col, gene_idx in enumerate(top2):
        B_mat[gene_idx, col] = float(cc_model.input_gain[gene_idx].detach().cpu().item())
    C_mat = np.eye(N, dtype=np.float64)
    D_mat = np.zeros((N, len(top2)), dtype=np.float64)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mat_path = out_path / f"dream4_net{net_id}_linear_system.mat"
    savemat(
        mat_path,
        {
            "A": A_mat, "B": B_mat, "C": C_mat, "D": D_mat,
            "x_star": x_star.reshape(-1, 1), "x_initial": x_star.reshape(-1, 1),
            "x_target": x_target_pheno.reshape(-1, 1),
            "top2_indices_1based": (top2 + 1).reshape(1, -1),
            "u_schedule": ctrl_res["pruned_u"], "t_grid": ctrl_res["t_grid"],
            "traj_reprogrammed": ctrl_res["trajectory_pruned"],
            "gene_names": np.array(dataset.gene_names, dtype=object),
        },
    )

    summary = {
        "network_id": net_id, "variant": variant,
        "baseline_train_nrmse": base_metrics["train_nrmse"], "baseline_test_nrmse": base_metrics["test_nrmse"],
        "baseline_r_stab_pct": base_metrics["r_stab_pct"], "baseline_max_sym_eig": base_metrics["max_sym_eig"],
        "cc_train_nrmse": cc_metrics["train_nrmse"], "cc_test_nrmse": cc_metrics["test_nrmse"],
        "cc_r_stab_pct": cc_metrics["r_stab_pct"], "cc_max_sym_eig": cc_metrics["max_sym_eig"],
        "max_real_pole_A": float(np.max(np.real(eig_A))),
        "top2_targets_0based": top2.tolist(), "top2_gene_names": top2_names,
        "sparsity_index": float(ctrl_res["sparsity_index"]),
        "terminal_error_pruned": float(ctrl_res["terminal_error_pruned"]),
    }
    (out_path / f"dream4_net{net_id}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exported MATLAB workspace -> {mat_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate CC-NODE on DREAM4 Size 10")
    parser.add_argument("--net-id", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--all-nets", action="store_true", help="Benchmark all 5 Size 10 networks")
    parser.add_argument("--variant", type=str, default="noisy", choices=["noisy", "noexpnoise", "nonoise"])
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lambda-c", type=float, default=0.5)
    parser.add_argument("--alpha-margin", type=float, default=0.25)
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_ids: List[int] = [1, 2, 3, 4, 5] if args.all_nets else [args.net_id]
    rows = [
        run_network(nid, args.variant, args.epochs, args.lambda_c, args.alpha_margin, args.raw_dir, args.out_dir, device)
        for nid in net_ids
    ]

    if len(rows) > 1:
        csv_path = Path(args.out_dir) / f"dream4_benchmark_{args.variant}.csv"
        fieldnames = [k for k in rows[0].keys() if not isinstance(rows[0][k], list)]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in fieldnames})
        print(f"\nSaved consolidated benchmark table -> {csv_path}")


if __name__ == "__main__":
    main()
