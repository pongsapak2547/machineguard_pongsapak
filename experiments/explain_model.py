"""SHAP values of the deployed model: which features does it really use?

    python -m experiments.explain_model

Exact Shapley values (src/shapley.py) of the model's log-odds for the 1,500 test machines, against 100 random training
machines as background. The three one-hot grade columns count as one input, "Type". Failure types are only used to group
the machines afterwards. Writes results/shap.json.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.extra_analysis import deployed_splits, load_deployed
from src.data import TARGET, split_raw
from src.shapley import ExactShapley, input_groups

ROOT = Path(__file__).resolve().parents[1]
N_BACKGROUND, BACKGROUND_SEED, WORKERS = 100, 42, 12
FAILURE_TYPES = ["HDF", "PWF", "OSF", "TWF"]
EXAMPLE_ID = "L50864"  # the overstrain example shown in the web app


def ranking(values: np.ndarray, names: list[str]) -> list[dict]:
    return [{"feature": names[i], "value": float(values[i])} for i in np.argsort(-np.abs(values))]


def make_explainer() -> tuple[ExactShapley, object]:
    model, meta = load_deployed()
    s = deployed_splits(meta)
    rows = np.random.default_rng(BACKGROUND_SEED).choice(len(s.X_train), N_BACKGROUND, replace=False)
    return ExactShapley(model, s.X_train[rows], input_groups(meta["features"])), s


def explain(machines: np.ndarray) -> list[dict]:
    torch.set_num_threads(1)
    explainer, s = make_explainer()
    return [explainer(s.X_test[i]) for i in machines]


def main():
    explainer, s = make_explainer()
    _, _, test = split_raw()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = [r for part in pool.map(explain, np.array_split(np.arange(len(s.X_test)), WORKERS)) for r in part]
    values, names = np.array([r["shap"] for r in results]), explainer.names
    with torch.no_grad():
        log_odds = explainer.model(torch.from_numpy(s.X_test)).numpy().astype(float)
    gap = np.abs(values.sum(axis=1) + results[0]["base"] - log_odds).max()
    assert gap < 1e-3, f"SHAP values do not add up to the model output (gap {gap})"

    failed = test[TARGET].values == 1
    by_type = {}
    for code in FAILURE_TYPES:
        mask = failed & (test[code].values == 1)
        by_type[code] = {"machines": int(mask.sum()), "mean_shap": ranking(values[mask].mean(axis=0), names)}
    i = int(np.flatnonzero(test["Product ID"].values == EXAMPLE_ID)[0])

    out = {"method": "exact Shapley values of the log-odds", "n_background": N_BACKGROUND,
           "background_seed": BACKGROUND_SEED, "n_explained": len(s.X_test),
           "base_value": results[0]["base"], "max_additivity_gap": float(gap),
           "mean_abs_shap": ranking(np.abs(values).mean(axis=0), names), "by_failure_type": by_type,
           "example": {"id": EXAMPLE_ID, "log_odds": float(log_odds[i]),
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
