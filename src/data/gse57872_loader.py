from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

CORE_GBM_GENES = ["POU3F2", "SOX9", "OLIG1", "STAT3", "GFAP"]


@dataclass
class Gse57872Dataset:
    genes: List[str]
    cell_ids: List[str]
    patient_ids: List[str]
    expr_cells: np.ndarray
    pseudotime: np.ndarray
    time_binned: np.ndarray
    traj_binned: np.ndarray
    x_stem: np.ndarray
    x_diff: np.ndarray


def _svd_pca(X: np.ndarray, n_components: int) -> np.ndarray:
    X_centered = X - X.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(X_centered, full_matrices=False)
    k = min(n_components, u.shape[1])
    return u[:, :k] * s[:k]


def _compute_diffusion_pseudotime(features: np.ndarray, root_idx: int, n_components: int = 10) -> np.ndarray:
    dists = squareform(pdist(features, metric="euclidean"))
    sorted_d = np.sort(dists, axis=1)
    sigma = np.maximum(sorted_d[:, min(15, features.shape[0] - 1)], 1e-6)
    s2 = sigma[:, None] ** 2 + sigma[None, :] ** 2 + 1e-12
    K = np.sqrt(2.0 * sigma[:, None] * sigma[None, :] / s2) * np.exp(-(dists ** 2) / s2)
    np.fill_diagonal(K, 0.0)

    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(K.sum(axis=1), 1e-12))
    T_sym = (d_inv_sqrt[:, None] * K) * d_inv_sqrt[None, :]

    evals, evecs = np.linalg.eigh(T_sym)
    idx_desc = np.argsort(evals)[::-1]
    evals, evecs = evals[idx_desc], evecs[:, idx_desc]

    lam = np.clip(evals[1 : 1 + n_components], -0.9999, 0.9999)
    psi = evecs[:, 1 : 1 + n_components] / d_inv_sqrt[:, None]
    diff_coords = psi * (lam / (1.0 - lam))[None, :]
    dpt_raw = np.linalg.norm(diff_coords - diff_coords[root_idx : root_idx + 1], axis=1)
    return (dpt_raw - dpt_raw.min()) / (dpt_raw.max() - dpt_raw.min() + 1e-12)


def load_gse57872_dataset(
    raw_dir: str | Path = "data/raw",
    target_genes: Optional[List[str]] = None,
    num_bins: int = 25,
    time_scale_max: float = 10.0,
    shift_nonnegative: bool = True,
) -> Gse57872Dataset:
    gz_files = sorted((Path(raw_dir) / "gse57872_optional").glob("*.txt.gz"))
    if not gz_files:
        raise FileNotFoundError(f"No .txt.gz file found under {Path(raw_dir) / 'gse57872_optional'}")
    df = pd.read_csv(gz_files[0], sep="\t", index_col=0)
    df.index = df.index.astype(str).str.strip()
    single_cell_cols = [c for c in df.columns if "_" in c and not c.endswith(("CSC", "FCS", "Tumor"))]
    df_sc = df[single_cell_cols]

    genes_req = list(target_genes or CORE_GBM_GENES)
    missing = [g for g in genes_req if g not in df_sc.index]
    if missing:
        raise KeyError(f"Requested genes {missing} not found in GSE57872 index.")

    X_all = df_sc.to_numpy(dtype=np.float64).T
    X_pca = _svd_pca(X_all, n_components=min(30, X_all.shape[0] - 1, X_all.shape[1]))

    X_sub = df_sc.loc[genes_req].to_numpy(dtype=np.float64).T
    if shift_nonnegative:
        X_sub = X_sub - X_sub.min(axis=0, keepdims=True)

    if "GFAP" in genes_req and len(genes_req) > 1:
        gfap_i = genes_req.index("GFAP")
        stem_cols = [i for i in range(len(genes_req)) if i != gfap_i]
        stem_score = X_sub[:, stem_cols].mean(axis=1) - X_sub[:, gfap_i]
    else:
        stem_score = X_sub.mean(axis=1)
    root_idx = int(np.argmax(stem_score))
    dpt = _compute_diffusion_pseudotime(X_pca, root_idx=root_idx)

    bin_edges = np.quantile(dpt, np.linspace(0.0, 1.0, num_bins + 1))
    traj_binned = np.zeros((num_bins, len(genes_req)), dtype=np.float64)
    for b in range(num_bins):
        mask = (dpt >= bin_edges[b]) & (dpt < bin_edges[b + 1]) if b < num_bins - 1 else (dpt >= bin_edges[b]) & (dpt <= bin_edges[b + 1])
        traj_binned[b] = X_sub[mask].mean(axis=0) if np.any(mask) else traj_binned[max(0, b - 1)]

    return Gse57872Dataset(
        genes=genes_req, cell_ids=single_cell_cols, patient_ids=[c.split("_")[0] for c in single_cell_cols],
        expr_cells=X_sub, pseudotime=dpt, time_binned=np.linspace(0.0, time_scale_max, num_bins),
        traj_binned=traj_binned, x_stem=traj_binned[:3].mean(axis=0), x_diff=traj_binned[-3:].mean(axis=0),
    )


def save_processed_gse57872(dataset: Gse57872Dataset, out_dir: str | Path = "data/processed/gse57872") -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_file = out_path / "gse57872_suva5_dpt.npz"
    np.savez(npz_file, expr_cells=dataset.expr_cells, pseudotime=dataset.pseudotime,
             time_binned=dataset.time_binned, traj_binned=dataset.traj_binned,
             x_stem=dataset.x_stem, x_diff=dataset.x_diff)
    (out_path / "gse57872_suva5_meta.json").write_text(json.dumps({
        "genes": dataset.genes, "num_single_cells": len(dataset.cell_ids),
        "traj_binned_shape": list(dataset.traj_binned.shape),
        "x_stem": dataset.x_stem.tolist(), "x_diff": dataset.x_diff.tolist(),
    }, indent=2), encoding="utf-8")
    return npz_file


if __name__ == "__main__":
    ds = load_gse57872_dataset()
    out = save_processed_gse57872(ds)
    print(f"[GSE57872] single_cells={len(ds.cell_ids)}, genes={ds.genes}, traj_binned={ds.traj_binned.shape} -> {out}")
    print("x_stem (early DPT):", np.round(ds.x_stem, 3))
    print("x_diff (late DPT): ", np.round(ds.x_diff, 3))
