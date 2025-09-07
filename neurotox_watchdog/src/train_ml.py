from __future__ import annotations
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight
from joblib import dump
from tqdm import tqdm
from .descriptors import smiles_to_features
from .utils import ensure_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV with columns: name,smiles,label")
    parser.add_argument("--out", default="models/model_rf.pkl", help="Output model path")
    parser.add_argument("--bits", type=int, default=2048)
    args = parser.parse_args()

    df = pd.read_csv(args.csv, comment='#')
    assert {"smiles","label"}.issubset(df.columns), "CSV must have smiles,label columns"
    X_list, y = [], df["label"].astype(int).values
    for smi in tqdm(df["smiles"].tolist(), desc="Featurizing"):
        x, _ = smiles_to_features(smi, n_bits=args.bits)
        X_list.append(x)
    X = np.stack(X_list)

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)

    # Handle imbalance with class weights
    classes = np.unique(y_tr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    cw = {int(c): float(w) for c, w in zip(classes, weights)}

    base = RandomForestClassifier(n_estimators=600, max_depth=None, n_jobs=-1, class_weight=cw, random_state=42)
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    model.fit(X_tr, y_tr)

    va_prob = model.predict_proba(X_va)[:,1]
    auroc = roc_auc_score(y_va, va_prob)
    auprc = average_precision_score(y_va, va_prob)

    print(f"Validation AUROC: {auroc:.3f} | AUPRC: {auprc:.3f}")
    ensure_dir(os.path.dirname(args.out))
    dump({"model": model, "bits": args.bits}, args.out)
    # Save metrics
    ensure_dir("outputs")
    with open("outputs/train_report.json", "w") as f:
        json.dump({"AUROC": auroc, "AUPRC": auprc}, f, indent=2)

if __name__ == "__main__":
    main()
