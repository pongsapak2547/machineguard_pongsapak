"""Random Search for the MLP with the 15 inputs of experiments.rule_features (train + validation rows only).

    python -m experiments.rule_tuning

Stage 1 ranks 120 sampled settings by alert cost on 2 5-Fold passes. Stage 2 re-measures the best 4 on the 10 passes and
5 seeds used for the current 15-input MLP, so both are compared pass by pass. A setting replaces the current one only if
it misses no more failures and costs less in at least 8 of the 10 passes. Writes results/rule_tuning.json.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from experiments.feature_search import fit_mlp, load
from experiments.rule_features import folds_of, oof_threshold, rows
from experiments.run_experiments import _init_worker
from experiments.wider_search import FOLDS, MEMBERS, STAGE2_PASSES, mean_of, score_pass
from src.data import rule_features
from train_final import MLP11

ROOT = Path(__file__).resolve().parents[1]
N_SAMPLES, SAMPLING_SEED, WORKERS, KEEP, MIN_WINS = 120, 2027, 20, 4, 8
STAGE1_PASSES = [4000, 4001]
SPACE = {
    "hidden": [(32, 16), (64, 32), (64, 64), (128, 64), (128, 128), (64, 64, 32)],
    "optimizer": ["adam", "adamw"],
    "batch_size": [16, 32, 64, 128],
    "dropout": [0.0, 0.05, 0.1, 0.2, 0.3],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "scheduler": ["none", "cosine"],
}
LR_RANGE = (3e-4, 6e-3)  # log-uniform


def sample_configs() -> dict:
    rng = np.random.default_rng(SAMPLING_SEED)
    out = {"current": (MLP11, False)}
    for i in range(N_SAMPLES):
        picked = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        lr = float(f"{np.exp(rng.uniform(*np.log(LR_RANGE))):.2g}")
        out[f"T{i + 1:03d}"] = (replace(MLP11, **picked, lr=lr, label=f"T{i + 1:03d}"), bool(rng.integers(2)))
    return out


def run_fold(job) -> np.ndarray:
    cfg, ema, split_seed, fold = job
    X, y, _ = load()
    X = np.c_[X, rule_features(rows()).values]
    tr, va = list(StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(X, y))[fold]
    sc = StandardScaler().fit(X[tr])
    return fit_mlp(cfg, ema, sc.transform(X[tr]).astype(np.float32), y[tr], sc.transform(X[va]).astype(np.float32), y[va])


def measure(ex, y, variants: dict, passes, members: int) -> dict:
    jobs = [(replace(c, seed=s * 10 + m), e, s, f) for c, e in variants.values()
            for s in passes for m in range(members) for f in range(FOLDS)]
    done = iter(list(ex.map(run_fold, jobs)))
    out = {}
    for name, (c, e) in variants.items():
        per_pass, oof = [], np.empty((len(passes) * members, len(y)))
        for i, s in enumerate(passes):
            scores = []
            for m in range(members):
                row = oof[i * members + m]
                folds = folds_of(y, s)
                for va in folds:
                    row[va] = next(done)
                scores.append(score_pass([(y[va], row[va]) for va in folds]))
            per_pass.append(mean_of(scores))
        out[name] = {"config": c.to_dict(), "ema": e, "mean": mean_of(per_pass), "passes": per_pass,
                     "oof_threshold": oof_threshold(y, oof)}
    return out


def main():
    t0 = time.time()
    _, y, _ = load()
    variants = sample_configs()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        stage1 = measure(ex, y, variants, STAGE1_PASSES, 1)
        ranked = sorted(stage1, key=lambda n: stage1[n]["mean"]["cost"])
        print(f"stage 1 {time.time() - t0:.0f}s, current is number {ranked.index('current') + 1} of {len(ranked)}")
        for n in [*ranked[:8], "current"]:
            print("  ", n, {k: round(v, 3) for k, v in stage1[n]["mean"].items()}, flush=True)
        keep = [n for n in ranked if n != "current"][:KEEP]
        stage2 = measure(ex, y, {n: variants[n] for n in ["current", *keep]}, STAGE2_PASSES, MEMBERS)
    ref = stage2["current"]
    for n, r in stage2.items():
        r["wins"] = sum(a["cost"] < b["cost"] for a, b in zip(r["passes"], ref["passes"]))
        r["accepted"] = r["wins"] >= MIN_WINS and r["mean"]["fn"] <= ref["mean"]["fn"]
        c = r["config"]
        print(n, {k: round(v, 4 if k == "pr_auc" else 1) for k, v in r["mean"].items()}, "t", r["oof_threshold"],
              "wins", r["wins"], "accepted", r["accepted"], c["hidden"], c["optimizer"], c["lr"], "bs", c["batch_size"],
              "do", c["dropout"], "wd", c["weight_decay"], c["scheduler"], "ema", r["ema"])
    out = {"n_samples": N_SAMPLES, "sampling_seed": SAMPLING_SEED, "space": SPACE, "lr_range": LR_RANGE,
           "min_wins": MIN_WINS, "stage1": stage1, "stage2": stage2}
    (ROOT / "results" / "rule_tuning.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
