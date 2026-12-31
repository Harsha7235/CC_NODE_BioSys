"""Result 4: Interactive Decision Cockpit (3-Click Live Streamlit Dashboard for CC-NODE BioSys)."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
import torch
import matplotlib.pyplot as plt
import streamlit as st

from src.models.cc_node import (
    GeneNetworkVectorField,
    compute_batch_jacobian,
    compute_contraction_loss,
)
from src.control.optimal_reprogramming import (
    simulate_controlled_grn,
    solve_sparse_target_discovery,
)


st.set_page_config(
    page_title="CC-NODE BioSys | Interactive Decision Cockpit",
    layout="wide",
    initial_sidebar_state="expanded",
)


def rk4_integrate(model: GeneNetworkVectorField, x0: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    traj = [x0]
    x = x0
    for i in range(len(t_grid) - 1):
        dt = t_grid[i + 1] - t_grid[i]
        t_i = t_grid[i]
        k1 = model(t_i, x)
        k2 = model(t_i + 0.5 * dt, x + 0.5 * dt * k1)
        k3 = model(t_i + 0.5 * dt, x + 0.5 * dt * k2)
        k4 = model(t_i + dt, x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(x)
    return torch.stack(traj, dim=0)


def load_dataset_bundle(choice: str) -> Dict[str, object]:
    """Load preprocessed .npz + reference metadata for the chosen biological dataset."""
    if choice.startswith("DREAM4 Net 1"):
        net_id = 1
    elif choice.startswith("DREAM4 Net 2"):
        net_id = 2
    else:
        net_id = None

    if net_id is not None:
        npz_path = Path(f"data/processed/dream4_10/size10_net{net_id}_noisy.npz")
        meta_path = Path(f"data/processed/dream4_10/size10_net{net_id}_noisy_meta.json")
        mat_path = Path(f"results/dream4_net{net_id}_linear_system.mat")
        d = np.load(npz_path, allow_pickle=True)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            gnames = list(meta.get("gene_names", [f"G{i+1}" for i in range(d["wildtype"].shape[0])]))
        elif mat_path.exists():
            gnames = [str(g).strip() for g in np.asarray(sio.loadmat(str(mat_path))["gene_names"]).ravel()]
        else:
            gnames = [f"G{i+1}" for i in range(d["wildtype"].shape[0])]
        return {
            "name": choice,
            "gene_names": gnames,
            "t_np": d["time_scaled"],
            "trajs_np": d["trajectories"],
            "attractors_np": d["ts_steadystates"],
            "x_initial": d["wildtype"].astype(np.float64),
            "x_target": d["ts_steadystates"][0].astype(np.float64),
            "domain_bounds": (0.0, 1.5),
            "ood_upper": 3.0,
            "phase_bounds": (-0.3, 2.2),
            "t_span": (0.0, 3.0),
            "mat_path": str(mat_path),
        }

    if choice.startswith("IRMA"):
        npz_path = Path("data/processed/irma/irma_switch_on_off.npz")
        mat_path = Path("results/irma_linear_system.mat")
        d = np.load(npz_path, allow_pickle=True)
        gnames = ["CBF1", "GAL4", "SWI5", "GAL80", "ASH1"]
        return {
            "name": choice,
            "gene_names": gnames,
            "t_np": d["switch_off_time_scaled"],
            "trajs_np": d["switch_off_expr"][None, :, :],
            "attractors_np": d["switch_off_expr"][-1:, :],
            "x_initial": d["switch_on_expr"][-1].astype(np.float64),
            "x_target": d["switch_off_expr"][-1].astype(np.float64),
            "domain_bounds": (0.0, 0.25),
            "ood_upper": 0.5,
            "phase_bounds": (-0.05, 0.25),
            "t_span": (0.0, 5.0),
            "mat_path": str(mat_path),
        }

    npz_path = Path("data/processed/gse57872/gse57872_suva5_dpt.npz")
    mat_path = Path("results/gbm_suva5_linear_system.mat")
    d = np.load(npz_path, allow_pickle=True)
    gnames = ["POU3F2", "SOX9", "OLIG1", "STAT3", "GFAP"]
    return {
        "name": choice,
        "gene_names": gnames,
        "t_np": d["time_binned"],
        "trajs_np": d["traj_binned"][None, :, :],
        "attractors_np": np.stack([d["x_stem"], d["x_diff"]], axis=0),
        "x_initial": d["x_stem"].astype(np.float64),
        "x_target": d["x_diff"].astype(np.float64),
        "domain_bounds": (0.0, 13.0),
        "ood_upper": 15.0,
        "phase_bounds": (0.0, 14.5),
        "t_span": (0.0, 5.0),
        "mat_path": str(mat_path),
    }


def extract_control_solution(
    res: Dict[str, object],
    model_func,
    x_initial: np.ndarray,
    t_span: Tuple[float, float],
    B_mat: np.ndarray,
    num_genes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Defensively extract u_opt, t_grid, traj, and target indices from solve_sparse_target_discovery output."""
    u_opt = None
    for key in ("u_pruned", "u_sparse", "u_optimal", "u_schedule", "u"):
        if key in res and isinstance(res[key], np.ndarray) and res[key].ndim == 2:
            u_opt = np.asarray(res[key], dtype=np.float64)
            break
    if u_opt is None:
        for val in res.values():
            if isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[1] == num_genes:
                u_opt = np.asarray(val, dtype=np.float64)
                break
    if u_opt is None:
        raise KeyError(f"Could not find control schedule in keys: {list(res.keys())}")

    top_idx = None
    for key in ("top_indices", "top2_indices", "selected_targets", "target_indices", "active_indices", "top_k_indices"):
        if key in res:
            top_idx = [int(i) for i in np.asarray(res[key]).ravel()]
            break
    if top_idx is None:
        col_norms = np.linalg.norm(u_opt, axis=0)
        top_idx = np.argsort(col_norms)[::-1][:2].tolist()

    t_grid, traj = simulate_controlled_grn(
        t_span=t_span, x0=x_initial, u_matrix=u_opt, model_func=model_func, input_matrix=B_mat, substeps=4
    )
    return t_grid, traj, u_opt, top_idx


st.title("CC-NODE BioSys: Contraction-Constrained Neural ODE & Cell Reprogramming Cockpit")
st.caption(
    "Integrated 23AID201 Control Verification & AI in Systems Biology | "
    "Tsukamoto-Chung-Slotine (2021) + Chen et al. (2018) + Suva et al. (2014)"
)

with st.sidebar:
    st.header("3-Click Live Demo Controls")
    dataset_choice = st.selectbox(
        "1. Select Biological Dataset",
        [
            "DREAM4 Net 1 (10-Gene In-Silico)",
            "DREAM4 Net 2 (10-Gene Instability Stress Test)",
            "IRMA 5-Gene Real Yeast GRN",
            "Human Glioblastoma Reprogramming (GSE57872)",
        ],
    )
    epochs = st.slider("Training Epochs", min_value=100, max_value=400, value=200, step=50)
    lambda_c = st.slider("Contraction Penalty (lambda_c)", min_value=0.1, max_value=1.5, value=0.5, step=0.1)
    alpha_margin = st.slider("Contraction Margin (alpha)", min_value=0.05, max_value=0.5, value=0.25, step=0.05)

    run_train_btn = st.button("2. Run Identification & Stabilized Training", type="primary", use_container_width=True)

bundle = load_dataset_bundle(dataset_choice)
gene_names: List[str] = bundle["gene_names"]
num_genes = len(gene_names)

if run_train_btn:
    with st.spinner(f"Training Baseline NODE vs. CC-NODE on {dataset_choice}..."):
        torch.manual_seed(42)
        np.random.seed(42)
        t_np = bundle["t_np"]
        trajs_np = bundle["trajs_np"]
        attr_np = bundle["attractors_np"]
        lo, hi = bundle["domain_bounds"]
        ood_up = bundle["ood_upper"]

        t_t = torch.tensor(t_np, dtype=torch.float32)
        tr_t = torch.tensor(trajs_np, dtype=torch.float32)
        x0_b = tr_t[:, 0, :]
        attr_t = torch.tensor(attr_np, dtype=torch.float32)

        baseline = GeneNetworkVectorField(num_genes=num_genes, hidden_dim=64, use_decay_bias=False)
        cc_node = GeneNetworkVectorField(num_genes=num_genes, hidden_dim=64, use_decay_bias=True)

        def _train(model: GeneNetworkVectorField, contract: bool) -> float:
            opt = torch.optim.Adam(model.parameters(), lr=3e-3)
            for _ in range(epochs):
                opt.zero_grad()
                pred = rk4_integrate(model, x0_b, t_t).permute(1, 0, 2)
                loss = torch.mean((pred - tr_t) ** 2)
                if contract:
                    n_col = 32
                    idx_a = torch.randint(0, attr_t.shape[0], (n_col,))
                    x_loc = attr_t[idx_a] + 0.35 * (hi - lo) * torch.randn(n_col, num_genes)
                    x_glb = lo + (hi - lo) * torch.rand(n_col, num_genes)
                    l_c, _ = compute_contraction_loss(model, torch.cat([x_loc, x_glb], dim=0), alpha_margin=alpha_margin)
                    l_eq = torch.mean(model(torch.tensor(0.0), attr_t) ** 2)
                    loss = loss + lambda_c * l_c + 0.1 * l_eq
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            with torch.no_grad():
                pred = rk4_integrate(model, x0_b, t_t).permute(1, 0, 2)
                return float(torch.sqrt(torch.mean((pred - tr_t) ** 2)).item() / (np.std(trajs_np) + 1e-8))

        base_nrmse = _train(baseline, False)
        cc_nrmse = _train(cc_node, True)

        rng = np.random.default_rng(123)
        x_ood = torch.tensor(rng.uniform(lo, ood_up, size=(40, num_genes)), dtype=torch.float32)
        t_eval = torch.linspace(0.0, max(float(t_np[-1]) * 2.0, 6.0), 45)

        def _eval(model: GeneNetworkVectorField):
            with torch.no_grad():
                sim = rk4_integrate(model, x_ood, t_eval).permute(1, 0, 2).numpy()
            fin = np.all(np.isfinite(sim), axis=(1, 2))
            bnd = np.max(np.abs(sim), axis=(1, 2)) < max(10.0 * ood_up, 25.0)
            r_stab = 100.0 * float(np.mean(fin & bnd))
            jac = compute_batch_jacobian(model, x_ood)
            sym_j = 0.5 * (jac + jac.transpose(-1, -2))
            max_e = float(np.max(torch.linalg.eigvalsh(sym_j).detach().numpy()))
            return r_stab, max_e, sim

        b_stab, b_eig, b_sim = _eval(baseline)
        c_stab, c_eig, c_sim = _eval(cc_node)

        x_eq_t = torch.tensor(bundle["x_target"][None, :], dtype=torch.float32)
        A_eq = compute_batch_jacobian(cc_node, x_eq_t)[0].detach().numpy()

        st.session_state["trained"] = {
            "dataset": dataset_choice,
            "baseline": baseline,
            "cc_node": cc_node,
            "base_nrmse": base_nrmse,
            "cc_nrmse": cc_nrmse,
            "b_stab": b_stab,
            "c_stab": c_stab,
            "b_eig": b_eig,
            "c_eig": c_eig,
            "b_sim": b_sim,
            "c_sim": c_sim,
            "A_eq": A_eq,
        }
        st.session_state.pop("control_out", None)

with st.sidebar:
    st.divider()
    target_mode = st.radio(
        "Target Selection Mode",
        ["Auto Sparse L1 Discovery (Top-2)", "Manual Gene Selection"],
    )
    manual_genes = []
    if target_mode == "Manual Gene Selection":
        manual_genes = st.multiselect(
            "3a. Pick Target Genes",
            options=gene_names,
            default=[gene_names[0], gene_names[-1]],
        )
    run_ctrl_btn = st.button("3. Compute Optimal Therapeutic Actuation", use_container_width=True)

if "trained" not in st.session_state or st.session_state["trained"]["dataset"] != dataset_choice:
    st.info("Select a dataset in the sidebar and click **'2. Run Identification & Stabilized Training'** to start.")
    st.stop()

tr_state = st.session_state["trained"]
cc_node = tr_state["cc_node"]
baseline = tr_state["baseline"]
A_eq = tr_state["A_eq"]

if run_ctrl_btn:
    with st.spinner("Solving Sparse L1 Optimal Reprogramming Control..."):
        def model_np(x_vec: np.ndarray) -> np.ndarray:
            xt = torch.tensor(x_vec[None, :], dtype=torch.float32)
            with torch.no_grad():
                return cc_node(torch.tensor(0.0), xt)[0].numpy()

        if target_mode == "Manual Gene Selection" and len(manual_genes) > 0:
            sel_idx = [gene_names.index(g) for g in manual_genes]
            mask = np.zeros(num_genes, dtype=np.float64)
            mask[sel_idx] = 1.0
            B_ctrl = np.diag(mask)
            top_k = len(sel_idx)
            gamma_val = 0.02
        else:
            B_ctrl = np.eye(num_genes, dtype=np.float64)
            top_k = 2
            gamma_val = 0.15

        res = solve_sparse_target_discovery(
            model_func=model_np,
            x_initial=bundle["x_initial"],
            x_target=bundle["x_target"],
            t_span=bundle["t_span"],
            num_steps=15,
            gamma_l1=gamma_val,
            r_energy=0.01,
            q_terminal=20.0,
            u_bounds=(-3.0, 3.0),
            top_k=top_k,
            input_matrix=B_ctrl,
            maxiter=120,
        )
        t_grid, traj_ctrl, u_opt, top_idx = extract_control_solution(
            res, model_np, bundle["x_initial"], bundle["t_span"], B_ctrl, num_genes
        )
        if target_mode == "Manual Gene Selection" and len(manual_genes) > 0:
            top_idx = [gene_names.index(g) for g in manual_genes]

        st.session_state["control_out"] = {
            "t_grid": t_grid,
            "traj": traj_ctrl,
            "u_opt": u_opt,
            "top_idx": top_idx,
            "B_ctrl": B_ctrl[:, top_idx],
        }

tab1, tab2, tab3 = st.tabs([
    "Result 1: Stability Proof & Phase Portrait",
    "Result 2: Reprogramming Recipe & Dosage u*(t)",
    "Result 3: State-Space (A, B), Bode & Pole-Zero",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline Test NRMSE", f"{tr_state['base_nrmse']:.4f}")
    c2.metric("CC-NODE Test NRMSE", f"{tr_state['cc_nrmse']:.4f}")
    c3.metric("Baseline Stability (R_stab)", f"{tr_state['b_stab']:.1f}%", f"max eig {tr_state['b_eig']:+.3f}")
    c4.metric("CC-NODE Stability (R_stab)", f"{tr_state['c_stab']:.1f}%", f"max eig {tr_state['c_eig']:+.3f}")

    g_pair = st.session_state.get("control_out", {}).get("top_idx", [0, min(1, num_genes - 1)])
    g0, g1 = g_pair[0], g_pair[1] if len(g_pair) > 1 else (0 if g_pair[0] != 0 else 1)

    lo_p, hi_p = bundle["phase_bounds"]
    gv = np.linspace(lo_p, hi_p, 20)
    X0, X1 = np.meshgrid(gv, gv)
    x_eq = bundle["x_target"]
    pts = np.tile(x_eq[None, :], (X0.size, 1)).astype(np.float32)
    pts[:, g0] = X0.ravel()
    pts[:, g1] = X1.ravel()
    pts_t = torch.tensor(pts, dtype=torch.float32)

    fig_pp, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mdl, sim, lbl, col in [
        (axes[0], baseline, tr_state["b_sim"], f"Baseline NODE (max eig {tr_state['b_eig']:+.3f})", "#d62728"),
        (axes[1], cc_node, tr_state["c_sim"], f"CC-NODE (max eig {tr_state['c_eig']:+.3f})", "#1f77b4"),
    ]:
        with torch.no_grad():
            vel = mdl(torch.tensor(0.0), pts_t).numpy()
        U, V = vel[:, g0].reshape(X0.shape), vel[:, g1].reshape(X1.shape)
        ax.streamplot(X0, X1, U, V, color="gray", density=1.1, linewidth=0.8)
        for k in range(min(10, sim.shape[0])):
            if np.all(np.isfinite(sim[k])):
                ax.plot(sim[k, :, g0], sim[k, :, g1], color=col, alpha=0.65, lw=1.3)
        ax.scatter([x_eq[g0]], [x_eq[g1]], color="#2ca02c", marker="*", s=220, edgecolor="k", zorder=10)
        ax.set_xlim(lo_p, hi_p)
        ax.set_ylim(lo_p, hi_p)
        ax.set_xlabel(gene_names[g0])
        ax.set_ylabel(gene_names[g1])
        ax.set_title(lbl)
        ax.grid(True, alpha=0.3)
    st.pyplot(fig_pp)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Discovered Interaction Matrix A (Jacobian)")
        fig_hm, ax_hm = plt.subplots(figsize=(5.5, 4.2))
        im = ax_hm.imshow(A_eq, cmap="RdBu_r", vmin=-np.max(np.abs(A_eq)), vmax=np.max(np.abs(A_eq)))
        ax_hm.set_xticks(range(num_genes))
        ax_hm.set_xticklabels(gene_names, rotation=45, ha="right", fontsize=8)
        ax_hm.set_yticks(range(num_genes))
        ax_hm.set_yticklabels(gene_names, fontsize=8)
        fig_hm.colorbar(im, ax=ax_hm)
        st.pyplot(fig_hm)
    with col_b:
        st.subheader("Eigenvalue Spectrum (Hurwitz Check)")
        eigs = np.linalg.eigvals(A_eq)
        fig_eg, ax_eg = plt.subplots(figsize=(5.5, 4.2))
        ax_eg.axvline(0.0, color="red", linestyle="--", lw=1.5, label="Stability Boundary Re(s)=0")
        ax_eg.scatter(eigs.real, eigs.imag, s=90, color="#1f77b4", edgecolor="black")
        ax_eg.set_xlabel("Real Axis (Re(s))")
        ax_eg.set_ylabel("Imaginary Axis (Im(s))")
        ax_eg.set_title(f"Max Re(eig(A)) = {np.max(eigs.real):.4f} (< 0 => Stable)")
        ax_eg.grid(True, alpha=0.35)
        ax_eg.legend()
        st.pyplot(fig_eg)

with tab2:
    if "control_out" not in st.session_state:
        st.warning("Click **'3. Compute Optimal Therapeutic Actuation'** in the sidebar to generate Result 2 & Result 3.")
    else:
        co = st.session_state["control_out"]
        t_grid, traj_c, u_opt, top_idx = co["t_grid"], co["traj"], co["u_opt"], co["top_idx"]
        fig_r2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
        for i, gn in enumerate(gene_names):
            lw = 2.5 if i in top_idx else 1.1
            al = 1.0 if i in top_idx else 0.55
            ax1.plot(t_grid, traj_c[:, i], lw=lw, alpha=al, label=f"{gn} (TARGET)" if i in top_idx else gn)
        ax1.set_ylabel("Gene Expression")
        ax1.set_title("Controlled Gene Expression Trajectories x(t)")
        ax1.grid(True, alpha=0.35)
        ax1.legend(ncol=2, fontsize=8.5)

        t_u = np.linspace(float(t_grid[0]), float(t_grid[-1]), u_opt.shape[0] + 1)
        for idx in top_idx:
            vals = np.append(u_opt[:, idx], u_opt[-1, idx])
            ax2.step(t_u, vals, where="post", lw=2.3, label=f"u*({gene_names[idx]})")
        ax2.axhline(0.0, color="black", lw=0.9)
        ax2.set_xlabel("Time (scaled)")
        ax2.set_ylabel("Optimal Dosage u*(t)")
        ax2.set_title(f"Optimal Therapeutic Dosage Schedule (Targets: {', '.join(gene_names[i] for i in top_idx)})")
        ax2.grid(True, alpha=0.35)
        ax2.legend()
        st.pyplot(fig_r2)

        rel_err = float(np.linalg.norm(traj_c[-1] - bundle["x_target"]) / (np.linalg.norm(bundle["x_initial"] - bundle["x_target"]) + 1e-8))
        st.success(f"Relative Reprogramming Terminal Error: **{rel_err:.4f}** | Sparsity: **{1.0 - len(top_idx)/num_genes:.2f}**")

        rows = []
        for idx in top_idx:
            u_g = u_opt[:, idx]
            mode = "Activation (CRISPRa)" if np.mean(u_g) >= 0 else "Inhibition (CRISPRi)"
            rows.append({
                "Target Gene": gene_names[idx],
                "Action Type": mode,
                "Initial Dose u(0)": round(float(u_g[0]), 3),
                "Peak |Dose|": round(float(np.max(np.abs(u_g))), 3),
                "Final Dose u(T)": round(float(u_g[-1]), 3),
            })
        st.table(pd.DataFrame(rows))

with tab3:
    if "control_out" not in st.session_state:
        st.warning("Click **'3. Compute Optimal Therapeutic Actuation'** in the sidebar to inspect State-Space (A, B) & Bode plots.")
    else:
        co = st.session_state["control_out"]
        B_sub = co["B_ctrl"]
        top_idx = co["top_idx"]

        m1, m2 = st.columns(2)
        with m1:
            st.subheader("State Matrix A (Learned Jacobian)")
            st.dataframe(pd.DataFrame(np.round(A_eq, 3), index=gene_names, columns=gene_names))
        with m2:
            st.subheader("Input Matrix B (Drug Target Susceptibility)")
            st.dataframe(pd.DataFrame(np.round(B_sub, 3), index=gene_names, columns=[gene_names[i] for i in top_idx]))

        primary_out = top_idx[0]
        C_row = np.zeros((1, num_genes))
        C_row[0, primary_out] = 1.0
        sys_siso = signal.StateSpace(A_eq, B_sub[:, :1], C_row, np.zeros((1, 1)))
        w = np.logspace(-2, 2, 250)
        w, mag, phase = signal.bode(sys_siso, w=w)

        fig_bode, (ax_m, ax_p) = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=True)
        ax_m.semilogx(w, mag, lw=2.2, color="#1f77b4")
        ax_m.set_ylabel("Magnitude (dB)")
        ax_m.set_title(f"Bode Frequency Response ({gene_names[primary_out]} Channel) — Low-Pass Biochemical Noise Rejection")
        ax_m.grid(True, which="both", alpha=0.35)

        ax_p.semilogx(w, phase, lw=2.2, color="#ff7f0e")
        ax_p.set_xlabel("Frequency (rad/s)")
        ax_p.set_ylabel("Phase (deg)")
        ax_p.grid(True, which="both", alpha=0.35)
        st.pyplot(fig_bode)
