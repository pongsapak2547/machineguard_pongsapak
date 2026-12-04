"""Write models/summary.json (tuning journey + test comparison) for the web app's "About the model" tab.

    python -m experiments.export_summary
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

TOPICS = {
    "optimizer": "Optimizer",
    "learning_rate": "Learning rate",
    "scheduler": "LR schedule",
    "batch_size": "Batch size",
    "regularization": "Regularization",
    "architecture": "Hidden layers",
    "features": "Feature engineering",
    "class_weight": "Class weight",
}


def pr(item):
    return round(item["summary"]["pr_auc"]["mean"], 6)


def main():
    p1 = json.loads((RES / "phase1.json").read_text())
    p2 = json.loads((RES / "phase2.json").read_text())
    fin = json.loads((RES / "final.json").read_text())

    baseline = p1["features"][0]
    with_fe = p1["features"][1]
    best2 = max(p2["combined"], key=pr)

    tuning = []
    for key, topic in TOPICS.items():
        items = p1[key]
        best = max(items, key=pr)
        tuning.append({"topic": topic, "tried": [it["label"] for it in items],
                       "best": best["label"], "best_pr_auc": pr(best)})

    test = fin["test"]
    summary = {
        "baseline_pr_auc": pr(baseline),
        "baseline_best_epoch": round(baseline["summary"]["best_epoch"]["mean"], 1),
        "baseline_epochs": baseline["config"]["epochs"],
        "journey": [
            {"label": "Baseline (ตั้งค่าตาม Week 12, เทรนใหม่)", "pr_auc": pr(baseline)},
            {"label": "+ Feature engineering", "pr_auc": pr(with_fe)},
            {"label": "+ 64-32, Adam 3e-3, batch 32, Early Stopping", "pr_auc": pr(best2)},
            {"label": "+ 4 features จากกลไกการเสีย, 128-128, Dropout, L2",
             "pr_auc": round(fin["test_5seeds"]["final"]["val_pr_auc"]["mean"], 6)},
        ],
        "tuning": tuning,
        "combined": [{"label": it["label"], "pr_auc": pr(it)} for it in p2["combined"]],
        "test": {
            k: test[k] for k in ("never", "baseline", "mlp11", "final_default", "final")
        },
        "test_5seeds": {k: {m: v for m, v in d.items() if m != "runs"} for k, d in fin["test_5seeds"].items()},
        "kfold": fin.get("kfold5"),
        "ensemble": json.loads((RES / "ensemble.json").read_text(encoding="utf-8")),
    }
    out = ROOT / "models" / "summary.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
