"""Can the single MLP get better inputs? Feature sets and weight averaging, ranked by alert cost on 5-Fold.

    python -m experiments.feature_search

Feature sets on top of the 11 inputs of the final model:
  ratio : strain divided by the overstrain limit of the machine's grade (limit from the dataset description)
  pleN  : piecewise linear encoding, each numeric input is also given as N quantile bins fitted on the training rows
EMA averages the weights over training steps, so the result is still one MLP.
Every variant is measured on 3 Stratified 5-Fold passes with one seed, so small differences are not reliable. No variant
was clearly better than the rest; the search went on in experiments.rule_features with inputs from the failure rules.
The test set is never used. Writes results/feature_search.json.
"""
from __future__ import annotations

import copy
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from experiments.run_experiments import _init_worker
from experiments.wider_search import FOLDS, WORKERS, mean_of, score_pass
from src.data import make_splits
from src.model import MLP
from src.rules import STRAIN_MAX
from src.train import Config, make_optimizer, make_scheduler, set_seed
from train_final import MLP11

ROOT = Path(__file__).resolve().parents[1]
STAGE1_PASSES, EMA_DECAY = range(3000, 3003), 0.999
W057 = replace(MLP11, hidden=(128, 128), lr=5.6e-3, dropout=0.05, weight_decay=1e-4, scheduler="cosine")
FEATURES = {"base": (False, 0), "ratio": (True, 0), "ple8": (False, 8), "ple16": (False, 16),
            "ratio+ple8": (True, 8), "ratio+ple16": (True, 16)}


def load() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Unscaled train + validation rows. The test rows are not returned."""
    s = make_splits(engineered=True)
    return (s.scaler.inverse_transform(np.concatenate([s.X_train, s.X_val])),
            np.concatenate([s.y_train, s.y_val]), s.features)


def encode(X_tr: np.ndarray, X_va: np.ndarray, names: list[str], feats: str) -> list[np.ndarray]:
    ratio, bins = FEATURES[feats]
    if ratio:
        grades = {g: names.index(f"Type_{g}") for g in STRAIN_MAX}
        strain = names.index("Strain [min*Nm]")
        X_tr, X_va = (np.c_[X, X[:, strain] / sum(X[:, i].round() * STRAIN_MAX[g] for g, i in grades.items())]
                      for X in (X_tr, X_va))
    sc = StandardScaler().fit(X_tr)
    out = [[sc.transform(X)] for X in (X_tr, X_va)]
    if bins:
        for j in range(X_tr.shape[1]):
            if j < len(names) and names[j].startswith("Type_"):
                continue
            edges = np.unique(np.quantile(X_tr[:, j], np.linspace(0, 1, bins + 1)))
            for part, X in zip(out, (X_tr, X_va)):
                part.append(np.clip((X[:, [j]] - edges[:-1]) / np.diff(edges), 0, 1) - 0.5)
    return [np.concatenate(part, axis=1).astype(np.float32) for part in out]


def fit_mlp(cfg: Config, ema: bool, X_tr, y_tr, X_va, y_va) -> np.ndarray:
    """Same loop as src.train.train_model; with ema=True the averaged weights are validated and kept."""
    set_seed(cfg.seed)
    X, y, Xv, yv = map(torch.from_numpy, (X_tr, y_tr, X_va, y_va))
    model = MLP(X.shape[1], cfg.hidden, cfg.dropout, cfg.batch_norm)
    kept = copy.deepcopy(model) if ema else model
    opt = make_optimizer(cfg, model.parameters())
    sched = make_scheduler(cfg, opt)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(cfg.seed)
    best_loss, best, bad, step = float("inf"), None, 0, 0
    for _ in range(cfg.epochs):
        model.train()
        for idx in torch.randperm(len(X), generator=g).split(cfg.batch_size):
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
            if ema:
                step += 1
                d = min(EMA_DECAY, (1 + step) / (10 + step))
                with torch.no_grad():
                    for a, b in zip(kept.parameters(), model.parameters()):
                        a.lerp_(b, 1 - d)
        kept.eval()
        with torch.no_grad():
            val_loss = loss_fn(kept(Xv), yv).item()
        if sched is not None:
            sched.step()
        if val_loss < best_loss - 1e-5:
            best_loss, best, bad = val_loss, kept.predict_proba(Xv).numpy(), 0
        else:
            bad += 1
        if bad >= cfg.early_stopping:
            break
    return best


def run_fold(kind: str, feats: str, ema: bool, cfg: Config, split_seed: int, fold: int):
    X, y, names = load()
    tr, va = list(StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(X, y))[fold]
    X_tr, X_va = encode(X[tr], X[va], names, feats)
    if kind == "rf":
        rf = RandomForestClassifier(n_estimators=300, random_state=cfg.seed).fit(X_tr, y[tr])
        return y[va], rf.predict_proba(X_va)[:, 1]
    return y[va], fit_mlp(cfg, ema, X_tr, y[tr], X_va, y[va])


def call(job):
    return run_fold(*job)


def measure(ex, variants: dict, passes, members: int) -> dict:
    """Each variant: list of passes, each the mean over members of one full 5-Fold pass."""
    jobs = [(k, f, e, replace(c, seed=s * 10 + m), s, fold) for k, f, e, c in variants.values()
            for s in passes for m in range(members) for fold in range(FOLDS)]
    done = iter(list(ex.map(call, jobs)))
    return {name: [mean_of([score_pass([next(done) for _ in range(FOLDS)]) for _ in range(members)]) for _ in passes]
            for name in variants}


def show(title: str, res: dict):
    print(title)
    for name, p in sorted(res.items(), key=lambda kv: mean_of(kv[1])["cost"]):
        print(f"  {name:28s}", {k: round(v, 4 if k == "pr_auc" else 1) for k, v in mean_of(p).items()}, flush=True)


def main():
    t0 = time.time()
    configs = {"64-32": MLP11, "128-128": W057}
    variants = {f"{c} {f}{' ema' if e else ''}": ("mlp", f, e, configs[c])
                for c, f, e in itertools.product(configs, FEATURES, (False, True))}
    forests = {f"RF {f}": ("rf", f, False, MLP11) for f in ("base", "ratio")}
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        result = measure(ex, {**variants, **forests}, STAGE1_PASSES, 1)
    show(f"{time.time() - t0:.0f}s", result)
    out = {"ema_decay": EMA_DECAY, "configs": {k: c.to_dict() for k, c in configs.items()}, "features": FEATURES,
           "variants": {n: {"mean": mean_of(p), "passes": p} for n, p in result.items()}}
    (ROOT / "results" / "feature_search.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
