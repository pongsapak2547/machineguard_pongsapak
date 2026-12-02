"""Extra analysis for the web app's "About the model" tab. Every number is computed here
from the data and the deployed model; nothing is typed in by hand.

    python -m experiments.extra_analysis

Writes models/analysis.json with:
  combos         - combined configs (best-of-each-row vs final, ...), val PR-AUC over 5 seeds
  learning_curve - train/val loss per epoch of the deployed model (from results/final.json)
  confusion      - test-set confusion matrix of the deployed model at its threshold
  by_failure     - test-set recall per failure type (TWF/HDF/PWF/OSF/RNF used for evaluation only)
  baselines      - Logistic Regression and Random Forest on the same split and features,
                   threshold chosen on validation with the same cost rule as the MLP
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from experiments.run_experiments import SEEDS, _init_worker, _run, summarise
from src.data import TARGET, make_splits, split_raw
from src.model import MLP
from src.train import Config, metrics_at
from train_final import COST_FN, COST_FP, FINAL, cost, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
MODELS, RESULTS = ROOT / "models", ROOT / "results"
FAILURE_TYPES = {
    "TWF": "Tool wear failure (เครื่องมือสึกจนหัก)",
    "HDF": "Heat dissipation failure (ระบายความร้อนไม่ทัน)",
    "PWF": "Power failure (กำลังผิดปกติ)",
    "OSF": "Overstrain failure (รับแรงเกินพิกัด)",
    "RNF": "Random failure (เสียแบบสุ่ม)",
}


def combos():
    fe = Config(engineered=True)
    cfgs = [
        ("a1", "(a) รวมค่าดีที่สุดทุกแถว: SGD+Momentum lr 0.01, batch 16, BatchNorm, 128-64",
         replace(fe, optimizer="sgd_momentum", lr=0.01, batch_size=16, batch_norm=True, hidden=(128, 64))),
        ("a2", "(a) รวมค่าดีที่สุดทุกแถว: Adam lr 0.01, batch 16, BatchNorm, 128-64",
         replace(fe, optimizer="adam", lr=0.01, batch_size=16, batch_norm=True, hidden=(128, 64))),
        ("b", "(b) โมเดลสุดท้าย: Adam 0.003, batch 32, Early Stopping, 64-32", replace(FINAL)),
        ("c", "(c) โมเดลสุดท้าย + BatchNorm", replace(FINAL, batch_norm=True)),
        ("d", "(d) โมเดลสุดท้าย แต่ใช้ 128-64", replace(FINAL, hidden=(128, 64))),
    ]
    jobs = [replace(c, seed=s, label=key).to_dict() for key, _, c in cfgs for s in SEEDS]
    with ProcessPoolExecutor(max_workers=20, initializer=_init_worker) as ex:
        outs = list(ex.map(_run, jobs, chunksize=1))
    rows = []
    for key, label, c in cfgs:
        per = [m for cd, m, _ in outs if cd["label"] == key]
        s = summarise(per)
        rows.append({"key": key, "label": label, "config": replace(c, label=key).to_dict(),
                     "pr_auc_mean": s["pr_auc"]["mean"], "pr_auc_std": s["pr_auc"]["std"],
                     "f1_mean": s["f1"]["mean"], "best_epoch_mean": s["best_epoch"]["mean"],
                     "epochs_run_mean": s["epochs_run"]["mean"],
                     "per_seed_pr_auc": [m["pr_auc"] for m in per]})
    return rows


def load_deployed():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    model = MLP(len(meta["features"]), tuple(cfg["hidden"]), cfg["dropout"], cfg["batch_norm"])
    model.load_state_dict(torch.load(MODELS / "model.pt", map_location="cpu"))
    model.eval()
    return model, meta


def main():
    torch.set_num_threads(4)
    out = {"seeds": SEEDS, "cost": {"missed_failure": COST_FN, "false_alarm": COST_FP}}

    out["combos"] = combos()

    fin = json.loads((RESULTS / "final.json").read_text())
    h = fin["history"]["final"]
    best = int(np.argmin(h["val_loss"]))
    out["learning_curve"] = {"train_loss": h["train_loss"], "val_loss": h["val_loss"],
                             "best_epoch": best + 1, "stopped_epoch": len(h["val_loss"]),
                             "patience": FINAL.early_stopping, "max_epochs": FINAL.epochs}

    model, meta = load_deployed()
    thr = float(meta["threshold"])
    s = make_splits(engineered=True)
    with torch.no_grad():
        p_test = model.predict_proba(torch.from_numpy(s.X_test)).numpy()
        p_val = model.predict_proba(torch.from_numpy(s.X_val)).numpy()
    m = metrics_at(s.y_test, p_test, thr)
    out["confusion"] = {"threshold": thr, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                        "recall": m["recall"], "precision": m["precision"], "n": int(len(s.y_test))}

    _, _, test_raw = split_raw()
    alert = p_test >= thr
    fail = test_raw[TARGET].values == 1
    by = []
    for col, name in FAILURE_TYPES.items():
        flag = test_raw[col].values == 1
        cases = flag & fail
        n, caught = int(cases.sum()), int((cases & alert).sum())
        by.append({"type": col, "name": name, "cases": n, "caught": caught,
                   "recall": caught / n if n else None,
                   "flag_without_failure_label": int((flag & ~fail).sum())})
    out["by_failure"] = {"threshold": thr, "rows": by, "total_failures": int(fail.sum()),
                         "total_caught": int((fail & alert).sum()),
                         "multi_cause_failures": int((test_raw.loc[fail, list(FAILURE_TYPES)].sum(axis=1) > 1).sum()),
                         "no_cause_failures": int((test_raw.loc[fail, list(FAILURE_TYPES)].sum(axis=1) == 0).sum())}

    def evaluate(name, pv, pt, note):
        t, _, _ = pick_threshold(s.y_val, pv)
        mt = metrics_at(s.y_test, pt, t)
        return {"model": name, "note": note, "threshold": t,
                "val_pr_auc": float(metrics_at(s.y_val, pv, 0.5)["pr_auc"]),
                "pr_auc": mt["pr_auc"], "recall": mt["recall"], "precision": mt["precision"], "f1": mt["f1"],
                "tp": mt["tp"], "fn": mt["fn"], "fp": mt["fp"], "cost": cost(mt)}

    lr = LogisticRegression(max_iter=2000, random_state=42).fit(s.X_train, s.y_train)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(s.X_train, s.y_train)
    out["baselines"] = {
        "features": s.features,
        "rows": [
            evaluate("Logistic Regression", lr.predict_proba(s.X_val)[:, 1], lr.predict_proba(s.X_test)[:, 1],
                     "scikit-learn, max_iter 2000"),
            evaluate("Random Forest", rf.predict_proba(s.X_val)[:, 1], rf.predict_proba(s.X_test)[:, 1],
                     "scikit-learn, 300 trees, random_state 42"),
            evaluate("MLP (โมเดลสุดท้าย)", p_val, p_test, "PyTorch, 64-32, Adam 0.003"),
        ],
    }
    assert abs(out["baselines"]["rows"][2]["threshold"] - thr) < 1e-9, "MLP threshold differs from deployed one"

    path = MODELS / "analysis.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if "errors" in old:
            out["errors"] = old["errors"]
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", path)
    print("\n== combos (val PR-AUC, 5 seeds) ==")
    for r in out["combos"]:
        print(f"{r['key']:3s} {r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f}  F1 {r['f1_mean']:.3f}  ep {r['epochs_run_mean']:.0f}  {r['label']}")
    print("\n== confusion ==", out["confusion"])
    print("\n== by failure ==")
    for r in by:
        print(r)
    print({k: v for k, v in out["by_failure"].items() if k != "rows"})
    print("\n== baselines (test) ==")
    for r in out["baselines"]["rows"]:
        print(f"{r['model']:22s} thr {r['threshold']:.2f} PR-AUC {r['pr_auc']:.3f} R {r['recall']:.3f} P {r['precision']:.3f} "
              f"TP {r['tp']} FN {r['fn']} FP {r['fp']} cost {r['cost']:.0f} (val PR-AUC {r['val_pr_auc']:.3f})")


if __name__ == "__main__":
    main()
