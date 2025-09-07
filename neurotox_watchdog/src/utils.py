from __future__ import annotations
import os, json, pathlib
from typing import Any, Dict

def ensure_dir(path: str) -> None:
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

def save_json(obj: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

def human_label(p: float, s: float, th_ml: float = 0.6, th_org: float = 0.6) -> str:
    if p >= th_ml and s >= th_org:
        return "High Risk"
    if p >= th_ml and s < th_org:
        return "Model-flagged (organoid low)"
    if p < th_ml and s >= th_org:
        return "Organoid-flagged (model low)"
    return "Likely Safe (within tested regime)"
