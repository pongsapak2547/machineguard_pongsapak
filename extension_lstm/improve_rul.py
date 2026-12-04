"""Round 2 of the life-prediction extension: a wider, equal search for all three models, chosen on training engines only.

    python extension_lstm/improve_rul.py

What is new against train_rul.py: longer windows (50, 80 cycles), smoothing of the noisy sensors, 5-Fold cross-validation
by engine instead of 3 splits, 24 random settings per model, and 5 fold models averaged into one prediction.
The test engines were already scored once in round 1. They choose nothing here and are scored after the search is done.
Finished runs are kept in .cache/rul_round2.jsonl, so an interrupted search continues. Writes results/rul_round2.json.
"""
from __future__ import annotations

import functools
import json

import numpy as np
import pandas as pd
import torch

import train_rul as base

SAMPLES, SAMPLING_SEED, FOLDS, SEARCH_SEED, FINAL_SEEDS = 24, 2026, 5, 100, (200, 201, 202, 203, 204)
FIRST_END = 30  # every setting is trained and scored on the same moments: cycle 30 and later
SMOOTHING = (None, 0.3, 0.1)  # weight of the newest reading in an exponential moving average over past cycles
STORE = base.HERE.parent / ".cache" / "rul_round2.jsonl"


def sample(kind: str) -> list[dict]:
    rng = np.random.default_rng(SAMPLING_SEED)
    pick = lambda options: options[rng.integers(len(options))]  # noqa: E731
    out = []
    for _ in range(SAMPLES):
        cfg = {"lr": float(f"{np.exp(rng.uniform(np.log(3e-4), np.log(5e-3))):.2g}"), "dropout": pick([0.0, 0.1, 0.2, 0.3]),
               "window": pick([30, 50, 80]), "smooth": pick(SMOOTHING)}
        if kind == "lstm_window":
            cfg.update(hidden=pick([32, 64, 128]), layers=pick([1, 2]))
        else:
            cfg["hidden"] = pick([(64, 32), (128, 64), (128, 128), (256, 128)])
        if kind == "mlp_latest":  # a snapshot has no past, so neither a window nor smoothing
            cfg.update(window=1, smooth=None)
        out.append(cfg)
    return out


def windows(df: pd.DataFrame, features: list[str], mean, std, window: int, smooth: float | None, last_only: bool = False):
    X, rul = [], []
    for _, g in df.groupby("engine"):
        v = pd.DataFrame((g[features].to_numpy() - mean) / std)
        v = (v.ewm(alpha=smooth, adjust=False).mean() if smooth else v).to_numpy(dtype=np.float32)
        padded = np.concatenate([np.repeat(v[:1], window - 1, axis=0), v])  # short histories repeat their first reading
        for end in [len(v)] if last_only else range(FIRST_END, len(v) + 1):
            X.append(padded[end - 1:end - 1 + window])
            rul.append(len(v) - end)
    return np.stack(X), np.array(rul, dtype=np.float32)


@functools.lru_cache(maxsize=12)
def prepare(seed: int, fold: int, window: int, smooth: float | None) -> dict:
    train = base.read("train")
    held = np.array_split(np.random.default_rng(seed).permutation(train["engine"].unique()), FOLDS)[fold]
    fit, val = train[~train["engine"].isin(held)], train[train["engine"].isin(held)]
    features = [c for c in base.COLS[2:] if fit[c].nunique() > 2]
    mean, std = fit[features].mean().to_numpy(), fit[features].std().to_numpy()
    (Xt, yt), (Xv, yv) = (windows(d, features, mean, std, window, smooth) for d in (fit, val))
    Xs, _ = windows(base.read("test"), features, mean, std, window, smooth, last_only=True)
    to = lambda a: torch.tensor(a, device=base.DEVICE)  # noqa: E731
    return {"X": to(Xt), "y": to(np.minimum(yt, base.RUL_CAP)), "Xv": to(Xv), "yv": to(np.minimum(yv, base.RUL_CAP)),
            "Xs": to(Xs), "features": features}


def run(kind: str, cfg: dict, seed: int, fold: int, done: dict, test: bool) -> dict:
    key = json.dumps([kind, cfg, seed, fold, test], sort_keys=True)
    if key not in done:
        d = prepare(seed, fold, cfg["window"], cfg["smooth"])
        base.WINDOW = cfg["window"]  # input size of the MLPs
        model, val, epoch, seconds = base.fit_model(kind, cfg, d, seed * 10 + fold)
        out = {"val_rmse": val, "best_epoch": epoch, "seconds": seconds, "parameters": sum(p.numel() for p in model.parameters())}
        if test:
            out["test"] = base.predict(model, base.view(kind, d["Xs"])).cpu().numpy().tolist()
        done[key] = out
        with STORE.open("a", encoding="utf-8") as f:
            f.write(json.dumps([key, out]) + "\n")
    return done[key]


def main():
    torch.use_deterministic_algorithms(True)
    STORE.parent.mkdir(exist_ok=True)
    done = dict(json.loads(line) for line in STORE.read_text(encoding="utf-8").splitlines()) if STORE.exists() else {}

    search = {}
    for kind in ("mlp_latest", "mlp_window", "lstm_window"):
        rows = [{"config": cfg, "val_rmse_runs": [run(kind, cfg, SEARCH_SEED, f, done, False)["val_rmse"] for f in range(FOLDS)]}
                for cfg in sample(kind)]
        for r in rows:
            r["val_rmse"] = float(np.mean(r["val_rmse_runs"]))
        search[kind] = sorted(rows, key=lambda r: r["val_rmse"])
        print(kind, "best on validation:", search[kind][0], flush=True)

    true = pd.read_csv(base.HERE / "data" / "RUL_FD001.txt", header=None)[0].to_numpy(dtype=float)
    out = {"dataset": "C-MAPSS FD001", "rul_cap": base.RUL_CAP, "alert_cycles": base.ALERT, "samples": SAMPLES,
           "sampling_seed": SAMPLING_SEED, "folds": FOLDS, "search_seed": SEARCH_SEED, "final_seeds": FINAL_SEEDS,
           "true_rul": true.tolist(), "models": {}}
    for kind, rows in search.items():
        runs, preds = [], []
        for seed in FINAL_SEEDS:
            folds = [run(kind, rows[0]["config"], seed, f, done, True) for f in range(FOLDS)]
            pred = np.mean([r["test"] for r in folds], axis=0)
            single = np.mean([base.test_scores(np.array(r["test"]), true)["rmse"] for r in folds])
            runs.append({"seed": seed, "val_rmse": float(np.mean([r["val_rmse"] for r in folds])),
                         "single_model_rmse": float(single), **base.test_scores(pred, true)})
            preds.append(pred.tolist())
        out["models"][kind] = {
            "config": rows[0]["config"], "parameters": folds[0]["parameters"], "search": rows, "runs": runs,
            "summary": {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                        for k in runs[0] if k not in ("seed", "due_engines")}, "test_predictions": preds}
    (base.HERE / "results" / "rul_round2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
