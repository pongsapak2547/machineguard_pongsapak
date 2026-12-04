"""ROC curves, specificity and NPV of the Baseline and the deployed model on the test set.

    python -m experiments.roc_analysis

The Baseline is retrained with the same seed and thread count as train_final.py and must reproduce the saved
test result. Writes results/roc.json.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

from experiments.extra_analysis import load_deployed
from src.data import make_splits
from src.train import metrics_at, train_model
from train_final import BASELINE

ROOT = Path(__file__).resolve().parents[1]


def describe(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    m = metrics_at(y, p, threshold)
    fpr, tpr, _ = roc_curve(y, p)
    return {"threshold": threshold, "roc_auc": m["roc_auc"], "tp": m["tp"], "fn": m["fn"], "fp": m["fp"], "tn": m["tn"],
            "recall": m["recall"], "specificity": m["tn"] / (m["tn"] + m["fp"]), "npv": m["tn"] / (m["tn"] + m["fn"]),
            "fpr": fpr.tolist(), "tpr": tpr.tolist()}


def main():
    torch.set_num_threads(4)
    saved = json.loads((ROOT / "results" / "final.json").read_text(encoding="utf-8"))["test"]
    raw, engineered = make_splits(engineered=False), make_splits(engineered=True)
    baseline = train_model(replace(BASELINE, seed=42), raw)[0]
    final, meta = load_deployed()
    out = {"baseline": describe(raw.y_test, baseline.predict_proba(torch.from_numpy(raw.X_test)).numpy(), 0.5),
           "final": describe(engineered.y_test, final.predict_proba(torch.from_numpy(engineered.X_test)).numpy(),
                             float(meta["threshold"]))}
    for key, name in (("baseline", "baseline@0.5"), ("final", f"final@{meta['threshold']}")):
        assert abs(out[key]["roc_auc"] - saved[name]["roc_auc"]) < 1e-6, f"{key} differs from results/final.json"
    path = ROOT / "results" / "roc.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", path)
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a not in ("fpr", "tpr")})


if __name__ == "__main__":
    main()
