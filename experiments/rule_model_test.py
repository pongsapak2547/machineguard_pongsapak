"""Train the chosen 15-input MLP (T027) and measure it on the test set next to the earlier MLPs, the bare rules and
Random Forest.

    python -m experiments.rule_model_test

Everything is fixed before the test rows are read: T027 and its threshold come from experiments.rule_confirm, the first
15-input MLP (mlp15) and Random Forest use the thresholds of experiments.rule_features. All thresholds are from
out-of-fold predictions. Seed 42. Writes results/rule_model_test.json.
train_final.py trains the same T027 again and saves it for the web app.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from experiments.rule_features import CAUSES
from src.data import SENSOR_COLS, TARGET, make_splits, rule_features, split_raw
from src.model import MLP
from src.train import Config, metrics_at, train_model
from train_final import FINAL, MLP11, cost

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(4)
    cv = json.loads((ROOT / "results" / "rule_features.json").read_text(encoding="utf-8"))["part2"]
    t_mlp, t_rf = (cv[f"{k} all4"]["single"]["oof_threshold"] for k in ("mlp", "rf"))
    confirm = json.loads((ROOT / "results" / "rule_confirm.json").read_text(encoding="utf-8"))
    assert confirm["winner"] == "T027"
    chosen = confirm["models"]["T027"]
    cfg = Config(**{**chosen["config"], "hidden": tuple(chosen["config"]["hidden"]), "seed": 42, "rules": True})
    assert {**cfg.to_dict(), "label": ""} == {**FINAL.to_dict(), "label": ""}, "train_final.FINAL is not T027"
    raw = split_raw()
    y = [d[TARGET].values.astype(np.float32) for d in raw]
    s11, s15 = make_splits(engineered=True), make_splits(engineered=True, rules=True)
    Z = [s15.X_train, s15.X_val, s15.X_test]
    first, _, _, p_first = train_model(replace(MLP11, rules=True), s15)
    model, hist, val, p_val = train_model(cfg, s15)
    rf = RandomForestClassifier(300, random_state=42, n_jobs=8).fit(Z[0], y[0])

    old_meta = json.loads((ROOT / "models" / "mlp11" / "model_meta.json").read_text(encoding="utf-8"))
    old = MLP(len(s11.features), MLP11.hidden)
    old.load_state_dict(torch.load(ROOT / "models" / "mlp11" / "model.pt"))
    rule = [((r := rule_features(d))["power_out"].eq(1) | r["heat_risk"].eq(1) | (r["strain_ratio"] > 1)).values.astype(float)
            for d in raw]
    proba = {  # name: (threshold, validation probabilities, test probabilities)
        "mlp11": (old_meta["threshold"], *(old.predict_proba(torch.from_numpy(x)).numpy() for x in (s11.X_val, s11.X_test))),
        "mlp15": (t_mlp, p_first, first.predict_proba(torch.from_numpy(Z[2])).numpy()),
        "T027": (chosen["final_threshold"], p_val, model.predict_proba(torch.from_numpy(Z[2])).numpy()),
        "rules": (0.5, rule[1], rule[2]),
        "rf15": (t_rf, *(rf.predict_proba(z)[:, 1] for z in Z[1:])),
    }
    out = {"features": s15.features, "config": cfg.to_dict(), "params": val["params"], "best_epoch": val["best_epoch"],
           "epochs_run": val["epochs_run"], "history": hist, "models": {}}
    d = raw[2]
    for name, (t, pv, pt) in proba.items():
        res = {"threshold": t}
        for part, yy, p in (("validation", y[1], pv), ("test", y[2], pt)):
            m = metrics_at(yy, p, t)
            res[part] = {**m, "cost": cost(m)}
        alarm, failed = pt >= t, y[2] == 1
        res["caught_by_cause"] = {c: [int((alarm & failed & (d[c] == 1)).sum()), int((failed & (d[c] == 1)).sum())]
                                  for c in CAUSES}
        res["no_cause"] = [int((alarm & failed & (d[CAUSES].sum(axis=1) == 0)).sum()),
                           int((failed & (d[CAUSES].sum(axis=1) == 0)).sum())]
        for key, mask in (("missed", ~alarm & failed), ("false_alarms", alarm & ~failed)):
            rows = d[mask].assign(proba=pt[mask]).sort_values("proba", ascending=False)
            res[key] = [{"product_id": r["Product ID"], **{c: float(r[c]) for c in SENSOR_COLS}, "proba": float(r["proba"]),
                         "cause": [c for c in CAUSES if r[c] == 1]} for _, r in rows.iterrows()]
        out["models"][name] = res
    assert out["models"]["mlp11"]["test"]["cost"] == old_meta["test_metrics"]["cost"], "deployed model differs"

    (ROOT / "results" / "rule_model_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("params", out["params"], "best epoch", out["best_epoch"], "of", out["epochs_run"])
    for name, r in out["models"].items():
        for part in ("validation", "test"):
            print(f"{name:6s} {part:10s}", {k: round(v, 3) for k, v in r[part].items()})
        print("   caught", r["caught_by_cause"], "no cause", r["no_cause"])
    for key in ("missed", "false_alarms"):
        print(key)
        for r in out["models"]["T027"][key]:
            print("  ", r["product_id"], [round(r[c], 1) for c in SENSOR_COLS], round(r["proba"], 3), r["cause"])


if __name__ == "__main__":
    main()
