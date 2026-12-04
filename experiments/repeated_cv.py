"""Paired comparison of the final model and the best Random Search sample: 10 x Stratified 5-Fold on train+validation.

    python -m experiments.repeated_cv

Both models see exactly the same 50 splits, so the score differences can be compared split by split.
The alert cost (10:1) is cross-fitted: the threshold for each fold is chosen on the other four folds.
The test set is never used here. Writes results/repeated_cv.json.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from experiments.run_experiments import _init_worker
from src.data import Splits, make_splits
from src.train import Config, train_model
from train_final import COST_FN, COST_FP, FINAL

ROOT = Path(__file__).resolve().parents[1]
REPEATS, FOLDS, WORKERS = 10, 5, 20
METRICS = ("pr_auc", "f1", "recall", "precision")
GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)  # same thresholds and tie rule as train_final.pick_threshold


def run_split(job: tuple[Config, int, int]) -> tuple[dict, np.ndarray, np.ndarray]:
    cfg, repeat, fold = job
    base = make_splits(engineered=cfg.engineered)
    X = base.scaler.inverse_transform(np.concatenate([base.X_train, base.X_val]))
    y = np.concatenate([base.y_train, base.y_val])
    tr, va = list(StratifiedKFold(FOLDS, shuffle=True, random_state=repeat).split(X, y))[fold]
    sc = StandardScaler().fit(X[tr])
    scaled = [sc.transform(X[i]).astype(np.float32) for i in (tr, va)]
    s = Splits(scaled[0], y[tr], scaled[1], y[va], base.X_test, base.y_test, sc, base.features)
    _, _, m, proba = train_model(replace(cfg, seed=repeat), s)
    return {k: float(m[k]) for k in METRICS}, y[va], np.asarray(proba)


def alert_cost(folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Missed failures, false alarms and cost over one full 5-Fold pass (8,500 machines)."""
    errors = []  # per fold: missed failures and false alarms at every threshold
    for y, proba in folds:
        alarm, failed = proba[:, None] >= GRID, y[:, None] == 1
        errors.append([(~alarm & failed).sum(axis=0), (alarm & ~failed).sum(axis=0)])
    errors = np.array(errors)
    fn = fp = 0
    for fold in errors:
        others_fn, others_fp = errors.sum(axis=0) - fold
        costs = others_fn * COST_FN + others_fp * COST_FP
        t = np.where(costs == costs.min())[0][-1]
        fn, fp = fn + fold[0][t], fp + fold[1][t]
    return {"fn": int(fn), "fp": int(fp), "cost": float(fn * COST_FN + fp * COST_FP)}


def main():
    search = json.loads((ROOT / "results" / "random_search.json").read_text(encoding="utf-8"))
    best = search["samples"][0]["config"]
    models = {"final": FINAL, "best_sample": Config(**{**best, "hidden": tuple(best["hidden"])})}
    splits = [(r, f) for r in range(REPEATS) for f in range(FOLDS)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        runs = {name: list(ex.map(run_split, [(cfg, r, f) for r, f in splits])) for name, cfg in models.items()}
    rows = {name: [m for m, _, _ in run] for name, run in runs.items()}

    out = {"repeats": REPEATS, "folds": FOLDS, "metrics": {}}
    for k in METRICS:
        a, b = (np.array([row[k] for row in rows[name]]) for name in models)
        d = b - a
        # corrected resampled t statistic (Nadeau & Bengio): folds share training rows, so the plain SE is too small
        se = np.sqrt((1 / len(d) + 1 / (FOLDS - 1)) * d.var(ddof=1))
        out["metrics"][k] = {"final": {"mean": a.mean(), "std": a.std()}, "best_sample": {"mean": b.mean(), "std": b.std()},
                             "diff_mean": d.mean(), "t_corrected": d.mean() / se, "best_sample_wins": int((d > 0).sum()),
                             "ties": int((d == 0).sum()), "n_splits": len(d)}
    out["alert_cost"] = {name: [alert_cost([(y, p) for _, y, p in run[r * FOLDS:(r + 1) * FOLDS]]) for r in range(REPEATS)]
                         for name, run in runs.items()}
    out["per_split"] = rows
    (ROOT / "results" / "repeated_cv.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for k, v in out["metrics"].items():
        print(f"{k:10s} {v['final']['mean']:.4f} -> {v['best_sample']['mean']:.4f}  wins {v['best_sample_wins']}/{v['n_splits']}")
    for name, passes in out["alert_cost"].items():
        print(name, {k: round(float(np.mean([p[k] for p in passes])), 1) for k in ("fn", "fp", "cost")},
              "cost per pass:", [p["cost"] for p in passes])


if __name__ == "__main__":
    main()
