"""Train the final model, choose the alert threshold on VALIDATION by business cost,
then evaluate ONCE on the held-out TEST set and save the artefacts for the web app.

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
FINAL = Config(engineered=True, hidden=(64, 32), lr=3e-3, batch_size=32, epochs=150,
               early_stopping=25, label="Final (B)")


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
    X_all = build_features(df, cfg.engineered)
    y_all = df[TARGET].values.astype(np.float32)
    base = make_splits(engineered=cfg.engineered)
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
    MODELS.mkdir(exist_ok=True)
    report = {"cost": {"false_alarm": COST_FP, "missed_failure": COST_FN}}

    # ---- 1. baseline (Week 12 setup) and final model, seed 42 -------------------------
    s_base = make_splits(engineered=False)
    s_fin = make_splits(engineered=True)
    m_base, h_base, vm_base, vp_base = train_model(replace(BASELINE, seed=42), s_base)
    m_fin, h_fin, vm_fin, vp_fin = train_model(replace(FINAL, seed=42), s_fin)
    print(f"final model: best epoch {vm_fin['best_epoch']}, stopped at {vm_fin['epochs_run']}, params {vm_fin['params']}")

    # ---- 2. threshold on VALIDATION ------------------------------------------------------
    t_cost, t_f1, sweep = pick_threshold(s_fin.y_val, vp_fin)
    sens = {}
    for ratio in (5, 10, 20, 50):
        t, _, _ = pick_threshold(s_fin.y_val, vp_fin, c_fn=ratio, c_fp=1)
        sens[str(ratio)] = t
    print(f"threshold: cost-optimal {t_cost}  F1-optimal {t_f1}  sensitivity {sens}")
    report["threshold"] = {"cost_optimal": t_cost, "f1_optimal": t_f1, "by_cost_ratio": sens}
    report["val_sweep"] = sweep
    report["val"] = {
        "baseline@0.5": metrics_at(s_base.y_val, vp_base, 0.5),
        "final@0.5": metrics_at(s_fin.y_val, vp_fin, 0.5),
        "final@cost": metrics_at(s_fin.y_val, vp_fin, t_cost),
    }

    # ---- 3. ONE evaluation on TEST -------------------------------------------------------
    tp_base = m_base.predict_proba(torch.from_numpy(s_base.X_test)).numpy()
    tp_fin = m_fin.predict_proba(torch.from_numpy(s_fin.X_test)).numpy()
    n_test = len(s_fin.y_test)
    test = {
        "naive (never alarm)": metrics_at(s_fin.y_test, np.zeros(n_test), 0.5),
        "baseline@0.5": metrics_at(s_base.y_test, tp_base, 0.5),
        "final@0.5": metrics_at(s_fin.y_test, tp_fin, 0.5),
        f"final@{t_cost}": metrics_at(s_fin.y_test, tp_fin, t_cost),
    }
    for k, m in test.items():
        m["cost"] = cost(m)
    report["test"] = test

    # robustness: same configs with 5 seeds on test (threshold fixed beforehand)
    def seeds_on_test(cfg, splits, thr):
        ms = []
        for sd in SEEDS:
            mod, _, _, _ = train_model(replace(cfg, seed=sd), splits)
            p = mod.predict_proba(torch.from_numpy(splits.X_test)).numpy()
            ms.append(metrics_at(splits.y_test, p, thr))
        return {k: {"mean": float(np.mean([m[k] for m in ms])), "std": float(np.std([m[k] for m in ms]))}
                for k in ("f1", "recall", "precision", "pr_auc", "fp", "fn")}

    report["test_5seeds"] = {
        "baseline@0.5": seeds_on_test(BASELINE, s_base, 0.5),
        "final@0.5": seeds_on_test(FINAL, s_fin, 0.5),
        f"final@{t_cost}": seeds_on_test(FINAL, s_fin, t_cost),
    }

    # PR curves for plotting
    report["pr_curve"] = {}
    for name, y, p in [("baseline", s_base.y_test, tp_base), ("final", s_fin.y_test, tp_fin)]:
        pr, rc, _ = precision_recall_curve(y, p)
        report["pr_curve"][name] = {"precision": pr.tolist(), "recall": rc.tolist(),
                                    "ap": float(average_precision_score(y, p))}
    report["history"] = {"baseline": h_base, "final": h_fin}

    # ---- 4. K-fold sanity check (train+val only) ----------------------------------------
    report["kfold5"] = {"baseline": kfold_check(BASELINE), "final": kfold_check(FINAL)}

    # ---- 5. save artefacts for the web app ----------------------------------------------
    torch.save(m_fin.state_dict(), MODELS / "model.pt")
    joblib.dump(s_fin.scaler, MODELS / "scaler.joblib")
    meta = {
        "config": FINAL.to_dict(),
        "features": s_fin.features,
        "threshold": t_cost,
        "cost": report["cost"],
        "test_metrics": test[f"final@{t_cost}"],
        "val_metrics": report["val"]["final@cost"],
    }
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    (RESULTS / "final.json").write_text(json.dumps(report, indent=1))

    print("\n== TEST (seed 42) ==")
    for k, m in test.items():
        print(f"{k:22s} F1 {m['f1']:.3f} R {m['recall']:.3f} P {m['precision']:.3f} PR-AUC {m['pr_auc']:.3f} "
              f"TP {m['tp']} FN {m['fn']} FP {m['fp']} cost {m['cost']:.0f}")
    print("\n== TEST 5 seeds ==")
    for k, d in report["test_5seeds"].items():
        print(k, {kk: f"{v['mean']:.3f}±{v['std']:.3f}" for kk, v in d.items()})
    print("\n== 5-fold CV (train+val) ==")
    for k, d in report["kfold5"].items():
        print(k, {kk: f"{v['mean']:.3f}±{v['std']:.3f}" for kk, v in d.items()})


if __name__ == "__main__":
    main()
