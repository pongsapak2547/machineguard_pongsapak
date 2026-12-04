"""Extra analysis for the web app's "About the model" tab. Every number is computed here
from the data and the deployed model; nothing is typed in by hand.

    python -m experiments.extra_analysis

Writes models/analysis.json with:
  combos         - combined configs with 11 inputs (best-of-each-row vs the chosen one, ...), val PR-AUC over 5 seeds
  learning_curve - train/val loss per epoch of the deployed model (from results/final.json)
  confusion      - test-set confusion matrix of the deployed model at its threshold
  by_failure     - test-set recall per failure type (TWF/HDF/PWF/OSF/RNF used for evaluation only)
  baselines      - Logistic Regression, Random Forest and the 3 documented rules next to the MLPs on the test set;
                   same 15 inputs, thresholds from out-of-fold predictions with the same cost rule
                   (the first MLP keeps its 11 inputs and validation threshold), plus cost in cross-validation
  features       - cross-validation and test results of the 4 rule inputs and of T027 (results/rule_*.json)
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from experiments.rule_features import oof_threshold
from experiments.run_experiments import SEEDS, _init_worker, _run, summarise
from experiments.wider_search import FOLDS, STAGE2_PASSES, score_pass
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import TARGET, make_splits, split_raw
from src.model import MLP
from src.train import Config, metrics_at
from train_final import COST_FN, COST_FP, FINAL, MLP11, cost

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
        ("b", "(b) ชุดที่เลือก: Adam 0.003, batch 32, Early Stopping, 64-32", replace(MLP11)),
        ("c", "(c) ชุด (b) + BatchNorm", replace(MLP11, batch_norm=True)),
        ("d", "(d) ชุด (b) แต่ใช้ 128-64", replace(MLP11, hidden=(128, 64))),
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


def compare(s, final_test: dict) -> dict:
    """Test and cross-validation results of the MLPs, the classic models and the bare rules."""
    read = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))
    cv, confirm, test = read("rule_features.json"), read("rule_confirm.json"), read("rule_model_test.json")["models"]
    assert [test["T027"]["test"][k] for k in ("tp", "fp")] == [final_test[k] for k in ("tp", "fp")], "T027 differs"
    X, y = s.scaler.inverse_transform(np.concatenate([s.X_train, s.X_val])), np.concatenate([s.y_train, s.y_val])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    passes = [StratifiedKFold(FOLDS, shuffle=True, random_state=seed) for seed in STAGE2_PASSES]
    oof = np.array([cross_val_predict(lr, X, y, cv=p, method="predict_proba")[:, 1] for p in passes])
    lr_cost = np.mean([score_pass([(y[va], row[va]) for _, va in p.split(X, y)])["cost"] for p, row in zip(passes, oof)])
    t_lr = oof_threshold(y, oof)
    p_lr = LogisticRegression(max_iter=2000, random_state=42).fit(s.X_train, s.y_train).predict_proba(s.X_test)[:, 1]
    m_lr = metrics_at(s.y_test, p_lr, t_lr)
    rules = cv["part1"]["rules_alone"]
    rows = [("lr", "Logistic Regression", "15 features", {**m_lr, "cost": cost(m_lr)}, float(lr_cost)),
            ("mlp11", "MLP ตัวแรก (64-32)", "11 features", test["mlp11"]["test"],
             cv["part2"]["mlp base"]["single"]["mean"]["cost"]),
            ("rf", "Random Forest", "15 features, 300 ต้น", test["rf15"]["test"],
             cv["part2"]["rf all4"]["single"]["mean"]["cost"]),
            ("rules", "กฎ 3 ข้อ (ไม่ใช้โมเดล)", "HDF, PWF, OSF ตามเอกสาร", test["rules"]["test"],
             rules["fn"] * COST_FN + rules["fp"] * COST_FP),
            ("final", "MLP (โมเดลสุดท้าย)", "15 features, 128-128", test["T027"]["test"],
             confirm["models"]["T027"]["cross_fitted"]["mean"]["cost"])]
    return {"rows": [{"key": k, "model": name, "note": note, "cv_cost": cv_cost,
                      **{x: m[x] for x in ("threshold", "pr_auc", "recall", "precision", "f1", "tp", "fn", "fp", "cost")}}
                     for k, name, note, m, cv_cost in rows]}


def feature_steps() -> dict:
    """The path from 11 inputs to the final model, all in cross-validation on train + validation."""
    read = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))
    cv, tuning, confirm = read("rule_features.json"), read("rule_tuning.json"), read("rule_confirm.json")
    part2, models = cv["part2"], confirm["models"]
    pick = lambda m: {k: m[k] for k in ("pr_auc", "fn", "fp", "cost")}
    return {"machines": cv["part1"]["rows"], "failures": cv["part1"]["failures"], "passes": len(confirm["passes"]),
            "steps": [{"label": "MLP 64-32, 11 features", **pick(part2["mlp base"]["single"]["mean"])},
                      {"label": "+ strain_ratio", **pick(part2["mlp strain_ratio"]["single"]["mean"])},
                      {"label": "+ ครบ 4 features (15 features)", **pick(part2["mlp all4"]["single"]["mean"])},
                      {"label": "จูนใหม่: 128-128 (T027)", **pick(tuning["stage2"]["T027"]["mean"])}],
            "tuned_settings": tuning["n_samples"],
            "confirm": {"before": pick(models["current"]["cross_fitted"]["mean"]),
                        "after": pick(models["T027"]["cross_fitted"]["mean"]),
                        "wins": confirm["cross_fitted"]["wins"]}}


def deployed_splits(meta: dict):
    return make_splits(meta["config"]["engineered"], meta["config"]["rules"])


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
    s = deployed_splits(meta)
    with torch.no_grad():
        p_test = model.predict_proba(torch.from_numpy(s.X_test)).numpy()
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

    out["baselines"] = compare(s, m)
    out["features"] = feature_steps()

    path = MODELS / "analysis.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if "errors" in old:
            out["errors"] = old["errors"]
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", path)
    print("\n== combos (val PR-AUC, 5 seeds) ==")
    for r in out["combos"]:
        print(f"{r['key']:3s} {r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f}  F1 {r['f1_mean']:.3f}  "
              f"ep {r['epochs_run_mean']:.0f}  {r['label']}")
    print("\n== confusion ==", out["confusion"])
    print("\n== by failure ==")
    for r in by:
        print(r)
    print({k: v for k, v in out["by_failure"].items() if k != "rows"})
    print("\n== baselines (test) ==")
    for r in out["baselines"]["rows"]:
        print(f"{r['model']:26s} thr {r['threshold']:.2f} PR-AUC {r['pr_auc']:.3f} R {r['recall']:.3f} P {r['precision']:.3f} "
              f"TP {r['tp']} FN {r['fn']} FP {r['fp']} cost {r['cost']:.0f} (CV cost {r['cv_cost']:.1f})")


if __name__ == "__main__":
    main()
