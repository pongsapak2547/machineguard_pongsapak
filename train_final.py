"""Train the final model (T027, 15 inputs) and the first tuned MLP (11 inputs), measure both on the TEST set and save the
artefacts for the web app.

The settings and the alert threshold of the final model were locked before its test run: both come from cross-validation
on train + validation (results/rule_confirm.json, results/threshold_oof.json). The threshold of the first MLP was chosen
on the validation split.

    python train_final.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from src.data import Splits, build_features, load_raw, make_splits, ID_COLS, LEAKAGE_COLS, TARGET
from src.train import Config, metrics_at, train_model

ROOT = Path(__file__).resolve().parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
SEEDS = [42, 7, 123, 2024, 31337]

# Business cost assumption (relative units, documented in the report):
#   false alarm  -> a technician inspects a healthy machine     = 1 unit
#   missed failure -> unplanned breakdown, downtime, scrap, rush repair = 10 units
COST_FP, COST_FN = 1.0, 10.0

BASELINE = Config(label="Baseline (ตั้งค่าตาม Week 12, เทรนใหม่)")
# first tuned model: 11 inputs, best of results/phase2.json
MLP11 = Config(engineered=True, hidden=(64, 32), lr=3e-3, batch_size=32, epochs=150,
               early_stopping=25, label="MLP 64-32, 11 inputs")
# final model: T027 of experiments.rule_tuning, confirmed on new splits and seeds by experiments.rule_confirm
FINAL = Config(engineered=True, rules=True, hidden=(128, 128), lr=3.6e-3, dropout=0.05, weight_decay=1e-4, batch_size=16,
               epochs=150, early_stopping=25, label="Final (T027)")


def cost(m: dict, c_fn=COST_FN, c_fp=COST_FP) -> float:
    return m["fn"] * c_fn + m["fp"] * c_fp


def pick_threshold(y, proba, c_fn=COST_FN, c_fp=COST_FP):
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    rows = [metrics_at(y, proba, t) for t in grid]
    costs = np.array([cost(r, c_fn, c_fp) for r in rows])
    f1s = np.array([r["f1"] for r in rows])
    # among equal-cost thresholds take the highest (fewest alarms)
    best_cost = grid[np.where(costs == costs.min())[0][-1]]
    best_f1 = grid[int(np.argmax(f1s))]
    sweep = [{"t": float(t), "cost": float(c), **{k: r[k] for k in ("recall", "precision", "f1", "fp", "fn")}}
             for t, c, r in zip(grid, costs, rows)]
    return float(best_cost), float(best_f1), sweep


def kfold_check(cfg: Config, k: int = 5):
    """Stratified K-Fold on train+val (test untouched) to confirm the gain is not split luck."""
    df = load_raw().drop(columns=ID_COLS + LEAKAGE_COLS)
    X_all = build_features(df, cfg.engineered, cfg.rules)
    y_all = df[TARGET].values.astype(np.float32)
    base = make_splits(cfg.engineered, cfg.rules)
    # rebuild exactly the same train / val rows as make_splits (two-stage split), test excluded
    from sklearn.model_selection import train_test_split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_all, y_all, test_size=0.30, stratify=y_all, random_state=42)
    X_va, _, y_va, _ = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
    X_trva = pd.concat([X_tr, X_va])
    y_trva = np.concatenate([y_tr, y_va])
    out = []
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X_trva, y_trva)):
        sc = StandardScaler().fit(X_trva.values[tr])
        f = lambda idx: sc.transform(X_trva.values[idx]).astype(np.float32)
        s = Splits(f(tr), y_trva[tr], f(va), y_trva[va], base.X_test, base.y_test, sc, base.features)
        _, _, m, _ = train_model(replace(cfg, seed=42), s)
        out.append(m)
    return {k_: {"mean": float(np.mean([m[k_] for m in out])), "std": float(np.std([m[k_] for m in out]))}
            for k_ in ("f1", "recall", "precision", "pr_auc")}


def main():
    torch.set_num_threads(4)
    report = {"cost": {"false_alarm": COST_FP, "missed_failure": COST_FN}}
    plans = {"baseline": BASELINE, "mlp11": MLP11, "final": FINAL}
    splits = {k: make_splits(c.engineered, c.rules) for k, c in plans.items()}

    # ---- 1. train the three models, seed 42 ------------------------------------------------
    models, val_proba, report["history"], report["training"] = {}, {}, {}, {}
    for k, c in plans.items():
        models[k], report["history"][k], vm, val_proba[k] = train_model(replace(c, seed=42), splits[k])
        report["training"][k] = {"config": c.to_dict(), "inputs": len(splits[k].features),
                                 **{x: vm[x] for x in ("params", "best_epoch", "epochs_run")}}
        print(k, report["training"][k]["params"], "parameters, best epoch", vm["best_epoch"], "of", vm["epochs_run"])

    # ---- 2. thresholds: default, validation (mlp11), out-of-fold (final) --------------------
    oof = json.loads((RESULTS / "threshold_oof.json").read_text(encoding="utf-8"))
    thresholds = {"baseline": 0.5, "mlp11": pick_threshold(splits["mlp11"].y_val, val_proba["mlp11"])[0],
                  "final": oof["by_cost_ratio"]["10"]["threshold"]}
    report["thresholds"] = thresholds
    report["val"] = {k: metrics_at(splits[k].y_val, val_proba[k], thresholds[k]) for k in plans}

    # ---- 3. test set -----------------------------------------------------------------------
    y = splits["final"].y_test
    proba = {k: models[k].predict_proba(torch.from_numpy(splits[k].X_test)).numpy() for k in plans}
    test = {"never": metrics_at(y, np.zeros(len(y)), 0.5), **{k: metrics_at(y, proba[k], thresholds[k]) for k in plans},
            "final_default": metrics_at(y, proba["final"], 0.5)}
    for m in test.values():
        m["cost"] = cost(m)
    report["test"] = test

    # stability: same settings and threshold, 5 training seeds
    report["test_5seeds"] = {}
    for k, c in plans.items():
        ms = []
        for seed in SEEDS:
            model, _, vm, _ = train_model(replace(c, seed=seed), splits[k])
            m = metrics_at(y, model.predict_proba(torch.from_numpy(splits[k].X_test)).numpy(), thresholds[k])
            ms.append({"seed": seed, **m, "cost": cost(m), "val_pr_auc": vm["pr_auc"]})
        report["test_5seeds"][k] = {
            "runs": ms,
            **{x: {"mean": float(np.mean([m[x] for m in ms])), "std": float(np.std([m[x] for m in ms]))}
               for x in ("f1", "recall", "precision", "pr_auc", "tp", "fp", "fn", "cost", "val_pr_auc")}}

    report["pr_curve"] = {}
    for k in plans:
        pr, rc, _ = precision_recall_curve(y, proba[k])
        report["pr_curve"][k] = {"precision": pr.tolist(), "recall": rc.tolist(),
                                 "ap": float(average_precision_score(y, proba[k]))}

    # ---- 4. K-fold sanity check (train + validation only) -----------------------------------
    report["kfold5"] = {k: kfold_check(c) for k, c in plans.items()}

    # ---- 5. save artefacts: the final model for the web app, the first MLP for comparison ----
    for k, folder in (("final", MODELS), ("mlp11", MODELS / "mlp11")):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(models[k].state_dict(), folder / "model.pt")
        joblib.dump(splits[k].scaler, folder / "scaler.joblib")
        meta = {"config": plans[k].to_dict(), "features": splits[k].features, "threshold": thresholds[k], "cost": report["cost"],
                "test_metrics": test[k], "val_metrics": report["val"][k]}
        (folder / "model_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "final.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("\n== TEST (seed 42) ==")
    for k, m in test.items():
        print(f"{k:14s} t {m['threshold']:.2f} F1 {m['f1']:.3f} R {m['recall']:.3f} P {m['precision']:.3f} "
              f"PR-AUC {m['pr_auc']:.3f} TP {m['tp']} FN {m['fn']} FP {m['fp']} cost {m['cost']:.0f}")
    print("\n== TEST 5 seeds ==")
    for k, d in report["test_5seeds"].items():
        print(k, {x: f"{v['mean']:.3f}±{v['std']:.3f}" for x, v in d.items() if x != "runs"}, [r["cost"] for r in d["runs"]])
    print("\n== 5-fold CV (train+val) ==")
    for k, d in report["kfold5"].items():
        print(k, {x: f"{v['mean']:.3f}±{v['std']:.3f}" for x, v in d.items()})


if __name__ == "__main__":
    main()
