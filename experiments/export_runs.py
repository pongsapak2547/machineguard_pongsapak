"""Export every finished run of the wider search from .cache/ to CSV, so any model can be traced back to its settings.

    python -m experiments.export_runs

results/experiment_runs.csv    one row per trained network (one config, one fold, one seed)
results/experiment_models.csv  one row per model and stage, averaged over complete 5-Fold passes
Nothing is retrained. Each fold's threshold is chosen on the other four folds, exactly as in repeated_cv.alert_cost.
FN, FP and cost in the models file are per full pass (8,500 machines). train_seconds is wall time with many runs in
parallel, so it compares models with each other and is not the time of a run on an idle machine.
The test set is never used here.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.repeated_cv import GRID, alert_cost
from experiments.wider_search import CACHE, FOLDS, MEMBERS, ROOT, STAGE1_PASSES, STAGE2_PASSES, sample_configs
from src.train import Config
from train_final import COST_FN, COST_FP

RESULTS = ROOT / "results"
SETTINGS = ["hidden_layers", "hidden_units", "learning_rate", "dropout", "l2", "optimizer", "batch_size", "scheduler"]


def settings(cfg: Config) -> dict:
    return {"hidden_layers": len(cfg.hidden), "hidden_units": "-".join(map(str, cfg.hidden)), "learning_rate": cfg.lr,
            "dropout": cfg.dropout, "l2": cfg.weight_decay, "optimizer": cfg.optimizer, "batch_size": cfg.batch_size,
            "scheduler": cfg.scheduler}


def load_runs() -> dict:
    """{(stage, model_id, split_seed, member): {fold: run}} for every finished run in the cache."""
    known = {"Final", "R21", *(c.label for c in sample_configs())}
    groups: dict = {}
    for meta_file in Path(CACHE.location).rglob("metadata.json"):
        output = meta_file.with_name("output.pkl")
        if "run_fold" not in meta_file.parent.parent.name or not output.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cfg, split_seed, fold = eval(meta["input_args"]["job"], {"__builtins__": {}, "Config": Config})
        if cfg.label not in known:
            continue
        if split_seed in STAGE1_PASSES and cfg.seed == split_seed:
            stage, member = 1, 0
        elif split_seed in STAGE2_PASSES and cfg.seed // 10 == split_seed:
            stage, member = 2, cfg.seed % 10
        else:
            continue
        y, proba = joblib.load(output)
        groups.setdefault((stage, cfg.label, split_seed, member), {})[fold] = {
            "cfg": cfg, "y": y, "proba": proba, "seconds": meta["duration"]}
    return groups


def thresholds(folds: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """The threshold alert_cost uses for each fold: cheapest on the other folds, highest one on a tie."""
    cost = np.array([((p[:, None] < GRID) & (y[:, None] == 1)).sum(0) * COST_FN
                     + ((p[:, None] >= GRID) & (y[:, None] == 0)).sum(0) * COST_FP for y, p in folds])
    others = cost.sum(axis=0) - cost
    return [float(GRID[np.where(o == o.min())[0][-1]]) for o in others]


def rates(fn: float, fp: float, positives: int) -> dict:
    tp = positives - fn
    return {"recall": tp / positives, "precision": tp / (tp + fp) if tp + fp else 0.0}


def score(folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    return {"pr_auc": float(np.mean([average_precision_score(y, p) for y, p in folds])), **alert_cost(folds)}


def model_row(stage: int, label: str, kind: str, cfg: Config, passes: list[dict], seconds: float, positives: int) -> dict:
    mean = {k: float(np.mean([p[k] for p in passes])) for k in ("pr_auc", "fn", "fp", "cost")}
    return {"model_id": label, "stage": stage, "kind": kind, **settings(cfg), "pr_auc": mean["pr_auc"],
            **rates(mean["fn"], mean["fp"], positives), "fn": mean["fn"], "fp": mean["fp"], "total_cost": mean["cost"],
            "train_seconds": seconds, "scored_passes": len(passes)}


def main():
    groups = load_runs()
    runs, singles, members = [], {}, {}
    for (stage, label, split_seed, member), by_fold in sorted(groups.items()):
        complete = len(by_fold) == FOLDS
        ordered = [by_fold[f] for f in sorted(by_fold)]
        folds = [(r["y"], r["proba"]) for r in ordered]
        # the threshold of a fold needs the other four, so an unfinished pass has no alert scores yet
        chosen = thresholds(folds) if complete else [None] * len(folds)
        totals = {"fn": 0, "fp": 0}
        for fold, r, t in zip(sorted(by_fold), ordered, chosen):
            row = {"model_id": label, "stage": stage, "split_seed": split_seed, "fold": fold, "seed": r["cfg"].seed,
                   **settings(r["cfg"]), "pr_auc": float(average_precision_score(r["y"], r["proba"]))}
            if t is not None:
                alarm, failed = r["proba"] >= t, r["y"] == 1
                fn, fp = int((~alarm & failed).sum()), int((alarm & ~failed).sum())
                totals = {"fn": totals["fn"] + fn, "fp": totals["fp"] + fp}
                row.update(threshold=t, **rates(fn, fp, int(failed.sum())), fn=fn, fp=fp, total_cost=fn * COST_FN + fp * COST_FP)
            runs.append({**row, "train_seconds": r["seconds"]})
        if complete:
            s = score(folds)
            assert (s["fn"], s["fp"]) == (totals["fn"], totals["fp"]), (label, split_seed)
            seconds = float(np.mean([r["seconds"] for r in ordered]))
            singles.setdefault((stage, label), []).append((s, seconds))
            members.setdefault((stage, label, split_seed), []).append((folds, seconds))

    info = {(stage, label): next(iter(by_fold.values())) for (stage, label, _, _), by_fold in groups.items()}
    positives = int(sum(r["y"].sum() for r in next(g for g in groups.values() if len(g) == FOLDS).values()))
    models = [model_row(stage, label, "single", info[stage, label]["cfg"], [s for s, _ in v],
                        float(np.mean([t for _, t in v])), positives) for (stage, label), v in singles.items()]
    ensembles: dict = {}
    for (stage, label, _), v in members.items():
        if stage == 2 and len(v) == MEMBERS:
            mixed = [(v[0][0][f][0], np.mean([folds[f][1] for folds, _ in v], axis=0)) for f in range(FOLDS)]
            ensembles.setdefault(label, []).append((score(mixed), sum(t for _, t in v)))
    models += [model_row(2, label, f"ensemble of {MEMBERS}", info[2, label]["cfg"], [s for s, _ in v],
                         float(np.mean([t for _, t in v])), positives) for label, v in ensembles.items()]

    report = RESULTS / "wider_search.json"
    if report.exists():  # the CSV must tell the same story as the search's own summary
        saved = json.loads(report.read_text(encoding="utf-8"))
        expected = {(1, r["label"], "single"): r["cost"] for r in saved["stage1"]}
        for r in saved["stage2"]:
            expected[2, r["label"], "single"] = r["single"]["cost"]
            expected[2, r["label"], f"ensemble of {MEMBERS}"] = r["ensemble"]["cost"]
        got = {(m["stage"], m["model_id"], m["kind"]): m["total_cost"] for m in models}
        assert got.keys() == expected.keys() and all(abs(got[k] - expected[k]) < 1e-6 for k in got)
        print("matches results/wider_search.json")

    columns = ["model_id", "stage", "split_seed", "fold", "seed", *SETTINGS, "pr_auc", "threshold", "recall", "precision",
               "fn", "fp", "total_cost", "train_seconds"]
    run_table = pd.DataFrame(runs).reindex(columns=columns).astype({"fn": "Int64", "fp": "Int64"})
    model_table = pd.DataFrame(models).sort_values(["stage", "total_cost", "model_id"])
    run_table.round(6).to_csv(RESULTS / "experiment_runs.csv", index=False)
    model_table.round(6).to_csv(RESULTS / "experiment_models.csv", index=False)
    print(f"{len(run_table)} runs, {len(model_table)} model rows")


if __name__ == "__main__":
    main()
