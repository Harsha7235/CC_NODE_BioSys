"""
DREAM4 Size 10 loader and preprocessor for CC-NODE.

Handles the exact nested directory layout under `data/raw/dream4_10/extracted`
where multiple variants (noisy SDEs, no-exp-noise SDEs, noiseless ODEs,
gold standards) share filenames across subdirectories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Dream4Dataset:
    network_id: int
    variant: str
    gene_ids: List[str]
    gene_names: List[str]
    time_raw: np.ndarray          # shape: (T,)
    time_scaled: np.ndarray       # shape: (T,), scaled to [0, time_scale_max]
    trajectories: np.ndarray      # shape: (E, T, N)
    perturbations: np.ndarray     # shape: (E, N)
    control_inputs: np.ndarray    # shape: (E, T, N), piecewise u(t) = p for t < t_off else 0
    wildtype: np.ndarray          # shape: (N,)
    ts_steadystates: np.ndarray   # shape: (E, N)
    adjacency: np.ndarray         # shape: (N, N), A[src, dst] in {0, 1}
    signed_adjacency: np.ndarray  # shape: (N, N), in {-1, 0, +1}


def _find_size10_root(raw_dir: Path) -> Path:
    base = raw_dir / "dream4_10" / "extracted"
    if not base.exists():
        raise FileNotFoundError(f"Expected DREAM4 extracted directory at {base}")
    matches = [p for p in base.rglob("*") if p.is_dir() and p.name == "Size 10"]
    if not matches:
        raise FileNotFoundError(f"Could not find 'Size 10' directory under {base}")
    return matches[0]


def _pick_file(
    size10_root: Path,
    filename: str,
    preferred_parents: Optional[Tuple[str, ...]] = None,
    min_bytes: int = 1,
    anchor_root: Optional[Path] = None,
) -> Path:
    search_roots = [anchor_root, size10_root] if anchor_root is not None else [size10_root]
    candidates = []
    for root_dir in search_roots:
        found = [
            p for p in root_dir.rglob(filename)
            if p.is_file() and p.stat().st_size >= min_bytes
        ]
        if found:
            candidates = found
            break

    if not candidates:
        raise FileNotFoundError(f"File '{filename}' (>= {min_bytes} bytes) not found under {size10_root}")

    if preferred_parents:
        for parent_hint in preferred_parents:
            for p in candidates:
                if p.parent.name == parent_hint:
                    return p
        for parent_hint in preferred_parents:
            for p in candidates:
                if parent_hint in p.parts:
                    return p

    return sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]


def _parse_stacked_timeseries(tsv_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(tsv_path, sep="\t")
    df = df.dropna(how="all").reset_index(drop=True)
    time_col = df.columns[0]
    gene_cols = list(df.columns[1:])

    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).reset_index(drop=True)

    times = df[time_col].to_numpy(dtype=np.float64)
    values = df[gene_cols].to_numpy(dtype=np.float64)

    split_indices = [0]
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            split_indices.append(i)
    split_indices.append(len(times))

    blocks = [values[split_indices[k]:split_indices[k + 1]] for k in range(len(split_indices) - 1)]
    time_blocks = [times[split_indices[k]:split_indices[k + 1]] for k in range(len(split_indices) - 1)]

    lengths = {len(b) for b in blocks}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent trajectory lengths in {tsv_path}: {[len(b) for b in blocks]}")

    for tb in time_blocks[1:]:
        if not np.allclose(tb, time_blocks[0]):
            raise ValueError(f"Time grids differ across experiments in {tsv_path}")

    return time_blocks[0], np.stack(blocks, axis=0), gene_cols


def load_dream4_network(
    network_id: int,
    raw_dir: str | Path = "data/raw",
    variant: str = "noisy",
    time_scale_max: float = 10.0,
    perturbation_off_time: float = 500.0,
) -> Dream4Dataset:
    if network_id not in (1, 2, 3, 4, 5):
        raise ValueError("network_id must be 1..5 for DREAM4 Size 10")

    variant_map: Dict[str, Tuple[str, Tuple[str, ...]]] = {
        "noisy": ("", (f"insilico_size10_{network_id}", "SDEs with experimental noise")),
        "noexpnoise": ("_noexpnoise", ("SDEs without experimental noise",)),
        "nonoise": ("_nonoise", ("ODEs without experimental noise",)),
    }
    if variant not in variant_map:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(variant_map.keys())}")

    infix, preferred_dirs = variant_map[variant]
    prefix = f"insilico_size10_{network_id}"
    size10_root = _find_size10_root(Path(raw_dir))

    pert_path = _pick_file(size10_root, f"{prefix}_timeseries_perturbations.tsv", ("Perturbations",))
    network_bundle_root = pert_path.parent.parent

    ts_path = _pick_file(
        size10_root,
        f"{prefix}{infix}_timeseries.tsv",
        preferred_dirs,
        anchor_root=network_bundle_root,
    )
    wt_path = _pick_file(
        size10_root,
        f"{prefix}{infix}_wildtype.tsv",
        preferred_dirs,
        anchor_root=network_bundle_root,
    )
    ss_path = _pick_file(
        size10_root,
        f"{prefix}_timeseries_steadystates.tsv" if variant == "noisy" else f"{prefix}{infix}_timeseries_steadystates.tsv",
        preferred_dirs,
        anchor_root=network_bundle_root,
    )
    gname_path = _pick_file(
        size10_root, f"{prefix}_gene_names.tsv", ("Goldstandard",), anchor_root=network_bundle_root
    )
    gs_path = _pick_file(
        size10_root,
        f"{prefix}_goldstandard.tsv",
        ("DREAM4 gold standards", "Goldstandard"),
        min_bytes=300,
    )
    gs_signed_path = _pick_file(
        size10_root, f"{prefix}_goldstandard_signed.tsv", ("Goldstandard",), anchor_root=network_bundle_root
    )

    time_raw, trajectories, gene_ids = _parse_stacked_timeseries(ts_path)
    E, T, N = trajectories.shape

    pert_df = pd.read_csv(pert_path, sep="\t")
    perturbations = pert_df[gene_ids].to_numpy(dtype=np.float64)
    if perturbations.shape != (E, N):
        raise ValueError(f"Perturbations shape {perturbations.shape} != expected ({E}, {N})")

    wt_df = pd.read_csv(wt_path, sep="\t")
    wildtype = wt_df[gene_ids].to_numpy(dtype=np.float64).reshape(N)

    ss_df = pd.read_csv(ss_path, sep="\t")
    ts_steadystates = ss_df[gene_ids].to_numpy(dtype=np.float64)

    gname_df = pd.read_csv(gname_path, sep="\t")
    id_to_name = dict(zip(gname_df.iloc[:, 0].astype(str), gname_df.iloc[:, 1].astype(str)))
    gene_names = [id_to_name.get(gid, gid) for gid in gene_ids]

    idx_map = {gid: i for i, gid in enumerate(gene_ids)}
    adjacency = np.zeros((N, N), dtype=np.int64)
    gs_df = pd.read_csv(gs_path, sep="\t", header=None, names=["src", "dst", "label"])
    for _, row in gs_df.iterrows():
        s, d, lbl = str(row["src"]).strip(), str(row["dst"]).strip(), int(row["label"])
        if s in idx_map and d in idx_map:
            adjacency[idx_map[s], idx_map[d]] = lbl

    signed_adjacency = np.zeros((N, N), dtype=np.int64)
    gss_df = pd.read_csv(gs_signed_path, sep="\t", header=None, names=["src", "dst", "sign"])
    for _, row in gss_df.iterrows():
        s, d, sign = str(row["src"]).strip(), str(row["dst"]).strip(), str(row["sign"]).strip()
        if s in idx_map and d in idx_map:
            signed_adjacency[idx_map[s], idx_map[d]] = 1 if sign == "+" else (-1 if sign == "-" else 0)

    active_mask = (time_raw < perturbation_off_time).astype(np.float64)
    control_inputs = perturbations[:, None, :] * active_mask[None, :, None]

    t_max = float(time_raw[-1]) if time_raw[-1] > 0 else 1.0
    time_scaled = (time_raw / t_max) * time_scale_max

    return Dream4Dataset(
        network_id=network_id,
        variant=variant,
        gene_ids=gene_ids,
        gene_names=gene_names,
        time_raw=time_raw,
        time_scaled=time_scaled,
        trajectories=trajectories,
        perturbations=perturbations,
        control_inputs=control_inputs,
        wildtype=wildtype,
        ts_steadystates=ts_steadystates,
        adjacency=adjacency,
        signed_adjacency=signed_adjacency,
    )


def save_processed_dream4(
    dataset: Dream4Dataset,
    out_dir: str | Path = "data/processed/dream4_10",
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"size10_net{dataset.network_id}_{dataset.variant}"
    npz_file = out_path / f"{stem}.npz"
    meta_file = out_path / f"{stem}_meta.json"

    np.savez(
        npz_file,
        time_raw=dataset.time_raw,
        time_scaled=dataset.time_scaled,
        trajectories=dataset.trajectories,
        perturbations=dataset.perturbations,
        control_inputs=dataset.control_inputs,
        wildtype=dataset.wildtype,
        ts_steadystates=dataset.ts_steadystates,
        adjacency=dataset.adjacency,
        signed_adjacency=dataset.signed_adjacency,
    )
    meta = {
        "network_id": dataset.network_id,
        "variant": dataset.variant,
        "gene_ids": dataset.gene_ids,
        "gene_names": dataset.gene_names,
        "shape_trajectories": list(dataset.trajectories.shape),
        "num_true_edges": int(dataset.adjacency.sum()),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_file


if __name__ == "__main__":
    for net_id in range(1, 6):
        ds = load_dream4_network(net_id, variant="noisy")
        saved = save_processed_dream4(ds)
        print(
            f"[DREAM4 Net {net_id}] traj={ds.trajectories.shape}, "
            f"edges={int(ds.adjacency.sum())}, genes={ds.gene_names[:4]}... -> {saved}"
        )
