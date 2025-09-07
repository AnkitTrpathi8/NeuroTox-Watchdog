from __future__ import annotations
import argparse, json, os
import numpy as np
from joblib import load
from .descriptors import smiles_to_features
from .spike_features import load_spikes_csv, stress_index
from .utils import human_label

def fuse_scores(p_ml: float, s_org: float, th_ml: float = 0.6, th_org: float = 0.6):
    label = human_label(p_ml, s_org, th_ml, th_org)
    return {"p_ml": float(p_ml), "s_org": float(s_org), "label": label, "thresholds": {"ml": th_ml, "org": th_org}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--spikes", required=True)
    ap.add_argument("--th_ml", type=float, default=0.6)
    ap.add_argument("--th_org", type=float, default=0.6)
    args = ap.parse_args()

    pack = load(args.model)
    model = pack["model"]
    bits = pack.get("bits", 2048)

    x, _ = smiles_to_features(args.smiles, n_bits=bits)
    p_ml = float(model.predict_proba([x])[0,1])

    df = load_spikes_csv(args.spikes)
    mid = df["time_ms"].min() + (df["time_ms"].max()-df["time_ms"].min())/2.0
    res = stress_index(df[df["time_ms"]<mid], df[df["time_ms"]>=mid])

    fused = fuse_scores(p_ml, res["stress"], th_ml=args.th_ml, th_org=args.th_org)
    fused["organoid"] = res
    print(json.dumps(fused, indent=2))

if __name__ == "__main__":
    main()
