"""Confirm T027 of experiments.rule_tuning against the current 15-input MLP on splits and seeds never used before.

    python -m experiments.rule_confirm

10 new Stratified 5-Fold passes x 2 new seeds on train + validation. Both models choose their alert threshold in the same
way, from the out-of-fold predictions of the same pass with the 10:1 cost; no earlier threshold is used.
  cross_fitted (decides): the threshold of each fold comes from the other 4 folds of the pass
  per_pass (shown too)  : one threshold per pass, chosen and measured on the same out-of-fold predictions
Rule fixed before the run: T027 is accepted if it misses no more failures on average and costs less in at least 8 of 10
passes. The winner's deployment threshold is the cheapest one over all out-of-fold predictions of this run.
The test set is never used. Writes results/rule_confirm.json.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.feature_search import load
from experiments.rule_features import folds_of, oof_threshold
from experiments.rule_tuning import MIN_WINS, WORKERS, run_fold, sample_configs
from experiments.run_experiments import _init_worker
from experiments.wider_search import FOLDS, mean_of, score_pass
from train_final import COST_FN, COST_FP

ROOT = Path(__file__).resolve().parents[1]
PASSES, SEEDS = range(5000, 5010), 2


def at_own_threshold(y: np.ndarray, p: np.ndarray) -> dict:
    t = oof_threshold(y, p[None])
    fn, fp = int(((p < t) & (y == 1)).sum()), int(((p >= t) & (y == 0)).sum())
    return {"threshold": t, "fn": fn, "fp": fp, "cost": fn * COST_FN + fp * COST_FP}


def main():
    t0 = time.time()
    _, y, _ = load()
    variants = {n: sample_configs()[n] for n in ("T027", "current")}
    keys = [(n, i, m, f) for i in range(len(PASSES)) for m in range(SEEDS) for n in variants for f in range(FOLDS)]
    jobs = [(replace(variants[n][0], seed=PASSES[i] * 10 + m), variants[n][1], PASSES[i], f) for n, i, m, f in keys]
    oof = {n: np.empty((len(PASSES), SEEDS, len(y))) for n in variants}
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        for k, ((n, i, m, f), proba) in enumerate(zip(keys, ex.map(run_fold, jobs)), 1):
            oof[n][i, m, folds_of(y, PASSES[i])[f]] = proba
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    out = {"passes": list(PASSES), "seeds_per_pass": SEEDS, "min_wins": MIN_WINS, "models": {}}
    for n, p in oof.items():
        cross = [mean_of([score_pass([(y[va], row[va]) for va in folds_of(y, s)]) for row in rows])
                 for s, rows in zip(PASSES, p)]
        own = [[at_own_threshold(y, row) for row in rows] for rows in p]
        out["models"][n] = {"config": variants[n][0].to_dict(), "ema": variants[n][1],
                            "cross_fitted": {"mean": mean_of(cross), "passes": cross},
                            "per_pass": {"mean": mean_of([mean_of(o) for o in own]), "passes": own},
                            "final_threshold": oof_threshold(y, p.reshape(-1, len(y)))}
    new, old = out["models"]["T027"], out["models"]["current"]
    for view in ("cross_fitted", "per_pass"):
        a, b = new[view], old[view]
        flat = (lambda q: q) if view == "cross_fitted" else mean_of
        wins = sum(flat(u)["cost"] < flat(v)["cost"] for u, v in zip(a["passes"], b["passes"]))
        out[view] = {"wins": wins, "accepted": wins >= MIN_WINS and a["mean"]["fn"] <= b["mean"]["fn"]}
    out["winner"] = "T027" if out["cross_fitted"]["accepted"] else "current"
    (ROOT / "results" / "rule_confirm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, r in out["models"].items():
        print(n, "final threshold", r["final_threshold"])
        for view in ("cross_fitted", "per_pass"):
            print("  ", view, {k: round(v, 4) for k, v in r[view]["mean"].items()})
        print("   cost per pass", [p["cost"] for p in r["cross_fitted"]["passes"]])
    print({k: out[k] for k in ("cross_fitted", "per_pass", "winner")}, f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
