"""Extra experiment: does averaging 5 MLPs beat a single one? Run with the first tuned MLP (64-32, 11 inputs).

    python -m experiments.ensemble_check

Cross-validation numbers come from results/wider_search.json (run experiments.wider_search first). Then the 5 project
seeds are trained as in train_final.py, the threshold is chosen on validation by the same cost rule, and both models
are measured on the test set. Writes results/ensemble.json.
The single MLP was kept; that was decided after both test results were known, so the test set does not prove that either
model is better.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.data import make_splits
from src.train import metrics_at, train_model
from train_final import MLP11, SEEDS, cost, pick_threshold

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    torch.set_num_threads(4)
    search = json.loads((RESULTS / "wider_search.json").read_text(encoding="utf-8"))
    rows = {r["label"]: r for r in search["stage2"]}
    s = make_splits(engineered=True)
    val, test = [], []
    for seed in SEEDS:
        model, _, _, proba = train_model(replace(MLP11, seed=seed), s)
        val.append(proba)
        test.append(model.predict_proba(torch.from_numpy(s.X_test)).numpy())

    out = {"members": len(SEEDS), "member_seeds": SEEDS,
           "cross_validation": {"passes": len(rows["Final"]["single_passes"]), "machines": len(s.y_train) + len(s.y_val),
                                "failures": int(s.y_train.sum() + s.y_val.sum()),
                                "single": rows["Final"]["single"], "ensemble": rows["Final"]["ensemble"]},
           "validation": {}, "test": {}}
    for name, pv, pt in (("single", val[0], test[0]), ("ensemble", np.mean(val, axis=0), np.mean(test, axis=0))):
        t = pick_threshold(s.y_val, pv)[0]
        for part, y, p in (("validation", s.y_val, pv), ("test", s.y_test, pt)):
            m = metrics_at(y, p, t)
            out[part][name] = {**m, "cost": cost(m)}

    saved = json.loads((RESULTS / "final.json").read_text(encoding="utf-8"))["test"]
    single = out["test"]["single"]
    assert (saved["mlp11"]["threshold"], saved["mlp11"]["cost"]) == (single["threshold"], single["cost"]), (
        "single MLP differs from results/final.json")
    (RESULTS / "ensemble.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for part in ("cross_validation", "validation", "test"):
        for name in ("single", "ensemble"):
            print(part, name, {k: round(v, 3) for k, v in out[part][name].items()})


if __name__ == "__main__":
    main()
