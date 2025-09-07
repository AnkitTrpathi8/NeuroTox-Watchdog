from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import entropy
from .utils import ensure_dir, save_json

def load_spikes_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert {"time_ms","electrode_id"}.issubset(df.columns), "CSV must have time_ms,electrode_id"
    return df.sort_values(["electrode_id","time_ms"]).reset_index(drop=True)

def firing_rates(df: pd.DataFrame, duration_ms: float | None = None) -> dict:
    if duration_ms is None:
        duration_ms = df["time_ms"].max() - df["time_ms"].min()
    rates = df.groupby("electrode_id")["time_ms"].count() * (1000.0 / duration_ms)
    return rates.to_dict()

def isi_cv(df: pd.DataFrame) -> dict:
    cvs = {}
    for eid, sub in df.groupby("electrode_id"):
        t = sub["time_ms"].values
        isi = np.diff(t)
        if len(isi) < 2 or np.mean(isi) == 0:
            cvs[eid] = np.nan
        else:
            cvs[eid] = float(np.std(isi) / (np.mean(isi) + 1e-9))
    return cvs

def lz_complexity(sequence: np.ndarray) -> float:
    # simple Lempel–Ziv complexity on a binary sequence
    s = "".join(map(str, sequence.astype(int)))
    i, c, d = 0, 1, 1
    n = len(s)
    while True:
        if i + c > n: break
        sub = s[i:i+c]
        if s.find(sub, 0, i) == -1:
            d += 1
            i += c
            c = 1
        else:
            c += 1
        if i + c > n:
            d += 1
            break
    return d / max(1, n)

def raster_to_bins(df: pd.DataFrame, bin_ms: int = 10) -> tuple[np.ndarray, np.ndarray]:
    t0, t1 = df["time_ms"].min(), df["time_ms"].max()
    edges = np.arange(t0, t1 + bin_ms, bin_ms)
    eids = sorted(df["electrode_id"].unique())
    M = np.zeros((len(eids), len(edges)-1), dtype=np.float32)
    for i, eid in enumerate(eids):
        counts, _ = np.histogram(df[df.electrode_id == eid]["time_ms"].values, bins=edges)
        M[i] = counts
    return M, edges

def stress_index(df_baseline: pd.DataFrame, df_stim: pd.DataFrame, bin_ms: int = 10) -> dict:
    M_base, edges = raster_to_bins(df_baseline, bin_ms=bin_ms)
    M_stim, _ = raster_to_bins(df_stim, bin_ms=bin_ms)

    # Normalize by electrode
    def safe_mean(x): return float(np.nanmean(x)) if np.isfinite(x).all() else float(np.nanmean(np.nan_to_num(x)))
    rate_base = safe_mean(M_base.sum(axis=1))
    rate_stim  = safe_mean(M_stim.sum(axis=1))

    # Burstiness proxy = coefficient of variation of ISI histogram across electrodes
    # Compute per-electrode CV in binned domain
    cv_base = float(np.std(M_base, axis=1).mean() / (np.mean(M_base, axis=1).mean() + 1e-6))
    cv_stim = float(np.std(M_stim, axis=1).mean() / (np.mean(M_stim, axis=1).mean() + 1e-6))

    # Complexity via LZ on network-wide binary (threshold by >0 spikes)
    net_base = (M_base.sum(axis=0) > 0).astype(int)
    net_stim = (M_stim.sum(axis=0) > 0).astype(int)
    lz_base = lz_complexity(net_base)
    lz_stim = lz_complexity(net_stim)

    # Combine into a scalar stress score in [0,1] via logistic squash
    dr = (rate_stim - rate_base) / (rate_base + 1e-6)
    dcv = (cv_stim - cv_base)
    dlz = (lz_stim - lz_base)
    z = 0.8*abs(dcv) + 0.6*abs(dlz) + 0.4*abs(dr)
    s = 1.0 / (1.0 + np.exp(-3.0 * (z - 0.5)))
    return {
        "rate_base": rate_base, "rate_stim": rate_stim, "dr": dr,
        "cv_base": cv_base, "cv_stim": cv_stim, "dcv": dcv,
        "lz_base": lz_base, "lz_stim": lz_stim, "dlz": dlz,
        "stress": float(s)
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spikes", required=True, help="CSV of spike events with columns time_ms,electrode_id")
    parser.add_argument("--out", default="outputs/stress_index.json")
    parser.add_argument("--split_ms", type=float, default=60000.0, help="split file into baseline/stim halves at this boundary (toy)")
    args = parser.parse_args()

    df = load_spikes_csv(args.spikes)
    # Toy split: first half baseline, second half stim (replace with real segments)
    mid = df["time_ms"].min() + args.split_ms
    df_base = df[df["time_ms"] < mid]
    df_stim = df[df["time_ms"] >= mid]
    res = stress_index(df_base, df_stim)
    ensure_dir(os.path.dirname(args.out))
    save_json(res, args.out)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
