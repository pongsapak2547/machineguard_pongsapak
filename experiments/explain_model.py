"""SHAP values of the deployed model: which features does it really use?

    pip install -r requirements-analysis.txt
    python -m experiments.explain_model

Exact Shapley values of the model's log-odds for the 1,500 test machines, against 100 random training machines
as background. The three one-hot grade columns are added up as "Type". Failure types are only used to group the
machines afterwards. Writes results/shap.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import shap
import torch

from experiments.extra_analysis import load_deployed
from src.data import TARGET, TYPE_COLS, make_splits, split_raw

ROOT = Path(__file__).resolve().parents[1]
N_BACKGROUND, BACKGROUND_SEED = 100, 42
FAILURE_TYPES = ["HDF", "PWF", "OSF", "TWF"]
EXAMPLE_ID = "L50864"  # the overstrain example shown in the web app


def merge_type(values: np.ndarray, features: list[str]) -> tuple[np.ndarray, list[str]]:
    """Add up the SHAP values of the one-hot grade columns."""
    is_type = np.array([f in TYPE_COLS for f in features])
    merged = np.column_stack([values[:, ~is_type], values[:, is_type].sum(axis=1)])
    return merged, [f for f in features if f not in TYPE_COLS] + ["Type"]


def ranking(values: np.ndarray, names: list[str]) -> list[dict]:
    return [{"feature": names[i], "value": float(values[i])} for i in np.argsort(-np.abs(values))]


def main():
    model, meta = load_deployed()
    s = make_splits(engineered=True)
    _, _, test = split_raw()
    rng = np.random.default_rng(BACKGROUND_SEED)
    background = s.X_train[rng.choice(len(s.X_train), N_BACKGROUND, replace=False)]

    def log_odds(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy().astype(float)

    masker = shap.maskers.Independent(background, max_samples=N_BACKGROUND)
    result = shap.explainers.Exact(log_odds, masker)(s.X_test, silent=True)
    gap = np.abs(result.values.sum(axis=1) + result.base_values - log_odds(s.X_test)).max()
    assert gap < 1e-3, f"SHAP values do not add up to the model output (gap {gap})"

    values, names = merge_type(result.values, meta["features"])
    failed = test[TARGET].values == 1
    by_type = {}
    for code in FAILURE_TYPES:
        mask = failed & (test[code].values == 1)
        by_type[code] = {"machines": int(mask.sum()), "mean_shap": ranking(values[mask].mean(axis=0), names)}
    i = int(np.flatnonzero(test["Product ID"].values == EXAMPLE_ID)[0])

    out = {"method": "exact Shapley values of the log-odds", "n_background": N_BACKGROUND,
           "background_seed": BACKGROUND_SEED, "n_explained": len(s.X_test),
           "base_value": float(np.ravel(result.base_values)[0]), "max_additivity_gap": float(gap),
           "mean_abs_shap": ranking(np.abs(values).mean(axis=0), names), "by_failure_type": by_type,
           "example": {"id": EXAMPLE_ID, "log_odds": float(log_odds(s.X_test[i:i + 1])[0]),
                       "shap": ranking(values[i], names)}}
    path = ROOT / "results" / "shap.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", path)
    show = lambda rows, n: ", ".join(f"{r['feature']} {r['value']:+.2f}" for r in rows[:n])
    print("mean |SHAP|:", show(out["mean_abs_shap"], 9))
    for code, d in by_type.items():
        print(f"{code} ({d['machines']} machines):", show(d["mean_shap"], 4))
    print(EXAMPLE_ID, show(out["example"]["shap"], 4))


if __name__ == "__main__":
    main()
