from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

IRMA_GENES = ["CBF1", "GAL4", "SWI5", "GAL80", "ASH1"]


@dataclass
class IrmaDataset:
    gene_names: List[str]
    switch_on_time_min: np.ndarray
    switch_on_time_scaled: np.ndarray
    switch_on_expr: np.ndarray
    switch_on_se: np.ndarray
    switch_off_time_min: np.ndarray
    switch_off_time_scaled: np.ndarray
    switch_off_expr: np.ndarray
    switch_off_se: np.ndarray
    signed_adjacency: np.ndarray


def _find_sheet(sheets: Dict[str, pd.DataFrame], target_lower: str) -> pd.DataFrame:
    for name, df in sheets.items():
        if name.strip().lower() == target_lower:
            return df
    raise KeyError(f"Sheet matching '{target_lower}' not found. Available: {list(sheets.keys())}")


def _parse_irma_sheet(df: pd.DataFrame, is_switch_on: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    times, expr_rows, se_rows = [], [], []
    for idx in range(1, len(df)):
        raw_t = df.iloc[idx, 0]
        if pd.isna(raw_t):
            continue
        t_str = str(raw_t).strip()
        if t_str.lower().startswith("in figure"):
            break
        if is_switch_on:
            t_val = 0.0 if t_str == "Glc" else (10.0 if t_str == "Gal 0" else float(t_str))
        else:
            t_val = 0.0 if t_str == "GalRaf" else (1.0 if t_str == "Glc 0" else float(t_str))
        vals = [float(df.iloc[idx, c]) for c in range(1, 6)]
        ses = [float(df.iloc[idx, c]) if not pd.isna(df.iloc[idx, c]) else 0.0 for c in range(7, 12)]
        times.append(t_val)
        expr_rows.append(vals)
        se_rows.append(ses)
    return np.asarray(times, dtype=np.float64), np.asarray(expr_rows, dtype=np.float64), np.asarray(se_rows, dtype=np.float64)


def load_irma_dataset(raw_dir: str | Path = "data/raw", time_scale_max: float = 10.0) -> IrmaDataset:
    xls_files = sorted((Path(raw_dir) / "irma").glob("*.xls"))
    if not xls_files:
        raise FileNotFoundError(f"No .xls file found under {Path(raw_dir) / 'irma'}")
    sheets = pd.read_excel(xls_files[0], sheet_name=None, header=None)
    on_t, on_x, on_se = _parse_irma_sheet(_find_sheet(sheets, "average of all switch-on data"), True)
    off_t, off_x, off_se = _parse_irma_sheet(_find_sheet(sheets, "average of all switch-off data"), False)

    idx = {g: i for i, g in enumerate(IRMA_GENES)}
    adj = np.zeros((5, 5), dtype=np.int64)
    adj[idx["CBF1"], idx["GAL4"]] = 1
    adj[idx["GAL4"], idx["SWI5"]] = 1
    adj[idx["SWI5"], idx["CBF1"]] = 1
    adj[idx["SWI5"], idx["GAL80"]] = 1
    adj[idx["SWI5"], idx["ASH1"]] = 1
    adj[idx["ASH1"], idx["CBF1"]] = -1
    adj[idx["GAL80"], idx["GAL4"]] = -1

    return IrmaDataset(
        gene_names=list(IRMA_GENES),
        switch_on_time_min=on_t, switch_on_time_scaled=(on_t / on_t[-1]) * time_scale_max,
        switch_on_expr=on_x, switch_on_se=on_se,
        switch_off_time_min=off_t, switch_off_time_scaled=(off_t / off_t[-1]) * time_scale_max,
        switch_off_expr=off_x, switch_off_se=off_se,
        signed_adjacency=adj,
    )


def save_processed_irma(dataset: IrmaDataset, out_dir: str | Path = "data/processed/irma") -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_file = out_path / "irma_switch_on_off.npz"
    np.savez(
        npz_file,
        switch_on_time_min=dataset.switch_on_time_min, switch_on_time_scaled=dataset.switch_on_time_scaled,
        switch_on_expr=dataset.switch_on_expr, switch_on_se=dataset.switch_on_se,
        switch_off_time_min=dataset.switch_off_time_min, switch_off_time_scaled=dataset.switch_off_time_scaled,
        switch_off_expr=dataset.switch_off_expr, switch_off_se=dataset.switch_off_se,
        signed_adjacency=dataset.signed_adjacency,
    )
    (out_path / "irma_meta.json").write_text(json.dumps({
        "gene_names": dataset.gene_names,
        "switch_on_shape": list(dataset.switch_on_expr.shape),
        "switch_off_shape": list(dataset.switch_off_expr.shape),
    }, indent=2), encoding="utf-8")
    return npz_file


if __name__ == "__main__":
    ds = load_irma_dataset()
    out = save_processed_irma(ds)
    print(f"[IRMA] Switch-on={ds.switch_on_expr.shape}, Switch-off={ds.switch_off_expr.shape} -> {out}")
