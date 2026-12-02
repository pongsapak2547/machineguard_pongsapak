"""Run all tuning experiments on the VALIDATION set (test set is never touched here).

Every config is trained with 5 seeds and the metrics are averaged, because the
validation set only has 51 failures (1 missed failure = ~2% recall).

Usage:
    python -m experiments.run_experiments --phase 1   # one-factor-at-a-time from baseline
    python -m experiments.run_experiments --phase 2   # combined candidates
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = [42, 7, 123, 2024, 31337]

_SPLITS = {}


def _init_worker():
    import torch
    torch.set_num_threads(1)


def _run(cfg_dict: dict):
    from src.data import make_splits
    from src.train import Config, train_model

    cfg_dict = dict(cfg_dict)
    cfg_dict["hidden"] = tuple(cfg_dict["hidden"])
    cfg = Config(**cfg_dict)
    if cfg.engineered not in _SPLITS:
        _SPLITS[cfg.engineered] = make_splits(engineered=cfg.engineered)
    _, hist, m, _ = train_model(cfg, _SPLITS[cfg.engineered])
    return cfg.to_dict(), m, hist


def phase1_groups():
    from src.train import Config

    base = Config(label="Baseline (Adam 1e-3, bs64)")
    g = {}
    g["optimizer"] = [
        replace(base, optimizer="sgd", lr=0.01, label="SGD lr 0.01"),
        replace(base, optimizer="sgd_momentum", lr=0.01, label="SGD+Momentum 0.9 lr 0.01"),
        replace(base, optimizer="rmsprop", lr=1e-3, label="RMSprop lr 0.001"),
        replace(base, optimizer="adam", lr=1e-3, label="Adam lr 0.001"),
    ]
    g["learning_rate"] = [replace(base, lr=lr, label=f"Adam lr {lr:g}") for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)]
    g["scheduler"] = [
        replace(base, lr=3e-3, label="Constant lr 0.003"),
        replace(base, lr=3e-3, scheduler="step", label="StepLR (x0.3 every 30 ep)"),
        replace(base, lr=3e-3, scheduler="cosine", label="Cosine annealing"),
        replace(base, lr=3e-3, scheduler="plateau", label="ReduceLROnPlateau"),
    ]
    g["batch_size"] = [replace(base, batch_size=b, label=f"Batch {b}") for b in (16, 32, 64, 128, 256)]
    g["regularization"] = [
        replace(base, label="No regularization"),
        replace(base, dropout=0.2, label="Dropout 0.2"),
        replace(base, weight_decay=1e-4, label="L2 1e-4"),
        replace(base, batch_norm=True, label="Batch Normalization"),
        replace(base, early_stopping=20, label="Early Stopping (patience 20)"),
        replace(base, dropout=0.2, weight_decay=1e-4, early_stopping=20, label="Dropout + L2 + Early Stop"),
    ]
    g["architecture"] = [
        replace(base, hidden=(32, 16), label="32-16"),
        replace(base, hidden=(64, 32), label="64-32"),
        replace(base, hidden=(128, 64), label="128-64"),
        replace(base, hidden=(64, 64, 32), label="64-64-32"),
    ]
    g["features"] = [
        replace(base, label="8 features (raw)"),
        replace(base, engineered=True, label="11 features (+ engineered)"),
    ]
    g["class_weight"] = [
        replace(base, label="No class weight"),
        replace(base, class_weight=True, label="Class weight (balanced)"),
    ]
    return g


def phase2_groups():
    from src.train import Config

    # Phase 1 findings: engineered features, Batch Norm, wider net, higher LR and
    # smaller batches all helped (the baseline was still under-fitting at 100 epochs);
    # Dropout and class_weight hurt. Phase 2 combines the winners.
    fe = Config(engineered=True, label="")
    tuned = replace(fe, hidden=(64, 32), batch_norm=True, lr=3e-3, batch_size=32,
                    epochs=150, early_stopping=25)
    g = {}
    g["combined"] = [
        replace(fe, label="A: FE only (32-16, Adam 1e-3, bs64)"),
        replace(tuned, batch_norm=False, label="B: FE + 64-32 + lr3e-3 + bs32 + ES"),
        replace(tuned, label="C: B + BatchNorm"),
        replace(tuned, hidden=(128, 64), label="D: C with 128-64"),
        replace(tuned, scheduler="plateau", label="E: C + ReduceLROnPlateau"),
        replace(tuned, scheduler="cosine", lr=1e-2, batch_size=64, label="F: C + cosine lr1e-2 bs64"),
        replace(tuned, hidden=(128, 64), weight_decay=1e-4, label="G: D + L2 1e-4"),
        replace(tuned, dropout=0.1, label="H: C + Dropout 0.1"),
        replace(tuned, optimizer="sgd_momentum", lr=0.01, label="I: C with SGD+Momentum"),
    ]
    return g


def summarise(rows):
    keys = ["recall", "precision", "f1", "pr_auc", "roc_auc", "best_val_loss", "best_epoch",
            "epochs_run", "final_train_loss", "final_val_loss", "fp", "fn"]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": float(v.mean()), "std": float(v.std())}
    out["params"] = rows[0]["params"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    groups = phase1_groups() if args.phase == 1 else phase2_groups()
    jobs, index = [], []
    for gname, cfgs in groups.items():
        for ci, cfg in enumerate(cfgs):
            for seed in SEEDS:
                jobs.append(replace(cfg, seed=seed).to_dict())
                index.append((gname, ci))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        outputs = list(ex.map(_run, jobs, chunksize=1))
    print(f"{len(jobs)} runs in {time.time() - t0:.0f}s")

    result = {}
    for gname, cfgs in groups.items():
        result[gname] = []
        for ci, cfg in enumerate(cfgs):
            runs = [outputs[j] for j, key in enumerate(index) if key == (gname, ci)]
            per_seed = [m for _, m, _ in runs]
            hist42 = next(h for c, _, h in runs if c["seed"] == 42)
            result[gname].append({
                "label": cfg.label,
                "config": cfg.to_dict(),
                "summary": summarise(per_seed),
                "per_seed": per_seed,
                "history_seed42": hist42,
            })

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"phase{args.phase}.json"
    path.write_text(json.dumps(result, indent=1))
    print("saved", path)

    for gname, items in result.items():
        print(f"\n== {gname} ==")
        print(f"{'config':40s} {'F1':>12s} {'Recall':>12s} {'Prec':>12s} {'PR-AUC':>12s} {'bestVL':>7s} {'ep':>4s}")
        for it in items:
            s = it["summary"]
            f = lambda k: f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}"
            print(f"{it['label'][:40]:40s} {f('f1'):>12s} {f('recall'):>12s} {f('precision'):>12s} "
                  f"{f('pr_auc'):>12s} {s['best_val_loss']['mean']:7.4f} {s['best_epoch']['mean']:4.0f}")


if __name__ == "__main__":
    main()
