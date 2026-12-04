"""Random Search around the final model, to check that the hand-picked config was a good choice.

    python -m experiments.random_search

Samples 60 configs (fixed sampling seed), trains each with 5 seeds and ranks them by mean VALIDATION PR-AUC,
the same rule used for the final model. The best sample and the final model are then compared again with
Stratified 5-Fold on train+validation, because the winner of 60 tries looks better than it is on the
validation set that picked it. The test set is never used here. Writes results/random_search.json.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.run_experiments import SEEDS, _init_worker, _run, summarise
from src.train import Config
from train_final import MLP11, kfold_check

ROOT = Path(__file__).resolve().parents[1]
N_SAMPLES, SAMPLING_SEED, WORKERS = 60, 42, 20
SPACE = {
    "hidden": [(32, 16), (64, 32), (128, 64), (64, 64, 32)],
    "optimizer": ["adam", "rmsprop", "sgd_momentum"],
    "lr": (3e-4, 1e-2),  # log-uniform
    "batch_size": [16, 32, 64, 128],
    "dropout": [0.0, 0.1, 0.2],
    "weight_decay": [0.0, 1e-5, 1e-4],
    "batch_norm": [False, True],
    "scheduler": ["none", "cosine", "plateau"],
}


def sample_configs(n: int = N_SAMPLES, seed: int = SAMPLING_SEED) -> list[Config]:
    rng = np.random.default_rng(seed)
    configs = []
    for i in range(n):
        picked = {k: v[rng.integers(len(v))] for k, v in SPACE.items() if k != "lr"}
        lr = float(np.exp(rng.uniform(*np.log(SPACE["lr"]))))
        configs.append(replace(MLP11, **picked, lr=float(f"{lr:.2g}"), label=f"R{i + 1:02d}"))
    return configs


def run_configs(configs: list[Config]) -> list[dict]:
    jobs = [replace(c, seed=s).to_dict() for c in configs for s in SEEDS]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        outputs = list(ex.map(_run, jobs, chunksize=1))
    rows = []
    for i, cfg in enumerate(configs):
        per_seed = [m for _, m, _ in outputs[i * len(SEEDS):(i + 1) * len(SEEDS)]]
        s = summarise(per_seed)
        rows.append({"label": cfg.label, "config": cfg.to_dict(), "params": s["params"],
                     "pr_auc": s["pr_auc"], "f1": s["f1"], "best_val_loss": s["best_val_loss"],
                     "per_seed_pr_auc": [m["pr_auc"] for m in per_seed]})
    return rows


def main():
    t0 = time.time()
    final, *samples = run_configs([replace(MLP11, label="Final"), *sample_configs()])
    samples.sort(key=lambda r: -r["pr_auc"]["mean"])
    print(f"{(N_SAMPLES + 1) * len(SEEDS)} runs in {time.time() - t0:.0f}s")

    torch.set_num_threads(4)  # same as train_final.py, so the final model's 5-Fold result matches results/final.json
    best = samples[0]["config"]
    kfold = {"final": kfold_check(MLP11), "best_sample": kfold_check(Config(**{**best, "hidden": tuple(best["hidden"])}))}

    out = {"n_samples": N_SAMPLES, "sampling_seed": SAMPLING_SEED, "seeds": SEEDS, "space": SPACE, "final": final,
           "samples_above_final": sum(r["pr_auc"]["mean"] > final["pr_auc"]["mean"] for r in samples),
           "samples": samples, "kfold5": kfold}
    path = ROOT / "results" / "random_search.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", path)

    for r in [final, *samples[:10]]:
        c = r["config"]
        print(f"{r['label']:6s} {r['pr_auc']['mean']:.4f} ± {r['pr_auc']['std']:.4f}  {c['hidden']} {c['optimizer']} "
              f"lr {c['lr']:g} bs {c['batch_size']} do {c['dropout']} wd {c['weight_decay']:g} "
              f"bn {c['batch_norm']} {c['scheduler']}")
    print("samples above the final model:", out["samples_above_final"])
    for k, v in kfold.items():
        print(f"5-Fold {k}: {v['pr_auc']['mean']:.4f} ± {v['pr_auc']['std']:.4f}")


if __name__ == "__main__":
    main()
