"""Alert threshold of the final model (T027) for several cost ratios, from out-of-fold predictions.

    python -m experiments.threshold_oof

Repeats the T027 runs of experiments.rule_confirm (same 10 passes, splits and seeds) and keeps the probabilities, so the
whole cost curve can be drawn. The 10:1 threshold must equal the one locked in results/rule_confirm.json.
fn, fp and cost are averages per pass over 8,500 machines. The test set is never used. Writes results/threshold_oof.json.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.feature_search import load
from experiments.repeated_cv import GRID
from experiments.rule_confirm import PASSES, SEEDS
from experiments.rule_features import folds_of
from experiments.rule_tuning import WORKERS, run_fold
from experiments.run_experiments import _init_worker
from experiments.wider_search import FOLDS
from src.train import Config

RESULTS = Path(__file__).resolve().parents[1] / "results"
RATIOS = (5, 10, 20, 50)


def main():
    chosen = json.loads((RESULTS / "rule_confirm.json").read_text(encoding="utf-8"))["models"]["T027"]
    cfg = Config(**{**chosen["config"], "hidden": tuple(chosen["config"]["hidden"])})
    _, y, _ = load()
    keys = [(s, m, f) for s in PASSES for m in range(SEEDS) for f in range(FOLDS)]
    oof = np.empty((len(PASSES) * SEEDS, len(y)))
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        runs = ex.map(run_fold, [(replace(cfg, seed=s * 10 + m), chosen["ema"], s, f) for s, m, f in keys])
        for k, ((s, m, f), proba) in enumerate(zip(keys, runs)):
            oof[(k // FOLDS), folds_of(y, s)[f]] = proba
    failed = y == 1
    fn = np.array([((oof < t) & failed).sum(axis=1).mean() for t in GRID])
    fp = np.array([((oof >= t) & ~failed).sum(axis=1).mean() for t in GRID])
    tp = failed.sum() - fn

    def pick(ratio: int) -> int:
        cost = fn * ratio + fp
        return int(np.where(np.isclose(cost, cost.min()))[0][-1])  # ties take the highest threshold

    def describe(i: int, ratio: int) -> dict:
        return {"threshold": float(GRID[i]), "fn": float(fn[i]), "fp": float(fp[i]), "cost": float(fn[i] * ratio + fp[i]),
                "recall": float(tp[i] / failed.sum()), "precision": float(tp[i] / (tp[i] + fp[i]))}

    out = {"machines": len(y), "failures": int(failed.sum()), "passes": len(oof),
           "by_cost_ratio": {str(r): describe(pick(r), r) for r in RATIOS},
           "sweep": [{**describe(i, 10), "f1": float(2 * tp[i] / (2 * tp[i] + fp[i] + fn[i]))} for i in range(len(GRID))]}
    got = out["by_cost_ratio"]["10"]["threshold"]
    assert got == chosen["final_threshold"], f"{got} differs from the locked {chosen['final_threshold']}"
    (RESULTS / "threshold_oof.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r, v in out["by_cost_ratio"].items():
        print(f"{r}:1", {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
