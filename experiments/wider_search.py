"""Second, wider Random Search (200 configs) plus 5-member MLP ensembles, ranked by alert cost and PR-AUC.

    python -m experiments.wider_search

Stage 1 runs every config through one Stratified 5-Fold pass on train+validation and keeps a shortlist.
Stage 2 re-measures the shortlist and the current final model on 10 new 5-Fold passes, as single models and as
ensembles, so a config that was only lucky in stage 1 loses its lead. The test set is never used here.
Writes results/wider_search.json. Finished runs are kept in .cache/, so an interrupted search continues where it stopped.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from joblib import Memory
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from experiments.repeated_cv import alert_cost
from experiments.run_experiments import _init_worker
from src.data import Splits, make_splits
from src.train import Config, train_model
from train_final import FINAL

ROOT = Path(__file__).resolve().parents[1]
CACHE = Memory(ROOT / ".cache", verbose=0)
N_SAMPLES, SAMPLING_SEED, WORKERS, FOLDS = 200, 2026, 14, 5
STAGE1_PASSES, STAGE2_PASSES, MEMBERS, KEEP = [1000], range(2000, 2010), 5, 3
SPACE = {
    "hidden": [(64, 32), (128, 64), (64, 64), (64, 64, 32), (128, 64, 32), (128, 128)],
    "optimizer": ["adam", "adamw"],
    "batch_size": [16, 32, 64],
    "dropout": [0.0, 0.05, 0.1, 0.2, 0.3],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "scheduler": ["none", "cosine", "plateau"],
}
LR_RANGE = (3e-4, 6e-3)  # log-uniform


def sample_configs() -> list[Config]:
    rng = np.random.default_rng(SAMPLING_SEED)
    configs = []
    for i in range(N_SAMPLES):
        picked = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        lr = float(f"{np.exp(rng.uniform(*np.log(LR_RANGE))):.2g}")
        configs.append(replace(FINAL, **picked, lr=lr, label=f"W{i + 1:03d}"))
    return configs


def run_fold(job: tuple[Config, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Train cfg on one fold of one 5-Fold pass; return the held-out labels and probabilities."""
    cfg, split_seed, fold = job
    base = make_splits(engineered=cfg.engineered)
    X = base.scaler.inverse_transform(np.concatenate([base.X_train, base.X_val]))
    y = np.concatenate([base.y_train, base.y_val])
    tr, va = list(StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(X, y))[fold]
    sc = StandardScaler().fit(X[tr])
    X_tr, X_va = (sc.transform(X[i]).astype(np.float32) for i in (tr, va))
    _, _, _, proba = train_model(cfg, Splits(X_tr, y[tr], X_va, y[va], base.X_test, base.y_test, sc, base.features))
    return y[va], np.asarray(proba)


def cached_fold(job: tuple[Config, int, int]) -> tuple[np.ndarray, np.ndarray]:
    return CACHE.cache(run_fold)(job)


def score_pass(folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    return {"pr_auc": float(np.mean([average_precision_score(y, p) for y, p in folds])), **alert_cost(folds)}


def mean_of(passes: list[dict]) -> dict:
    return {k: float(np.mean([p[k] for p in passes])) for k in passes[0]}


def main():
    t0 = time.time()
    configs = [replace(FINAL, label="Final"), *sample_configs()]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        jobs = [(replace(c, seed=s), s, f) for c in configs for s in STAGE1_PASSES for f in range(FOLDS)]
        done = list(ex.map(cached_fold, jobs))
        stage1 = []
        for i, c in enumerate(configs):
            folds = done[i * FOLDS:(i + 1) * FOLDS]
            stage1.append({"label": c.label, "config": c.to_dict(), **score_pass(folds)})
        print(f"stage 1: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)

        sampled = stage1[1:]
        best = sorted(sampled, key=lambda r: r["cost"])[:KEEP] + sorted(sampled, key=lambda r: -r["pr_auc"])[:KEEP]
        labels = list(dict.fromkeys(["Final", *(r["label"] for r in best)]))
        search = json.loads((ROOT / "results" / "random_search.json").read_text(encoding="utf-8"))
        r21 = search["samples"][0]["config"]
        shortlist = [c for c in configs if c.label in labels] + [Config(**{**r21, "hidden": tuple(r21["hidden"])})]

        jobs = [(replace(c, seed=s * 10 + m), s, f) for c in shortlist for s in STAGE2_PASSES
                for f in range(FOLDS) for m in range(MEMBERS)]
        done = iter(list(ex.map(cached_fold, jobs)))
    stage2 = []
    for c in shortlist:
        single, ensemble = [], []
        for _ in STAGE2_PASSES:
            folds = [[next(done) for _ in range(MEMBERS)] for _ in range(FOLDS)]
            single.append(mean_of([score_pass([fold[m] for fold in folds]) for m in range(MEMBERS)]))
            ensemble.append(score_pass([(fold[0][0], np.mean([p for _, p in fold], axis=0)) for fold in folds]))
        stage2.append({"label": c.label, "config": c.to_dict(), "single": mean_of(single), "ensemble": mean_of(ensemble),
                       "single_passes": single, "ensemble_passes": ensemble})

    out = {"n_samples": N_SAMPLES, "sampling_seed": SAMPLING_SEED, "space": SPACE, "lr_range": LR_RANGE,
           "members": MEMBERS, "stage1": stage1, "stage2": stage2}
    (ROOT / "results" / "wider_search.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for r in stage2:
        c = r["config"]
        print(f"{r['label']:6s} {c['hidden']} {c['optimizer']} lr {c['lr']:g} bs {c['batch_size']} do {c['dropout']} "
              f"wd {c['weight_decay']:g} {c['scheduler']}")
        for kind in ("single", "ensemble"):
            print(f"   {kind:9s}", {k: round(v, 4 if k == "pr_auc" else 1) for k, v in r[kind].items()})
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
