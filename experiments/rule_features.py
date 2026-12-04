"""Do inputs built from the documented AI4I failure rules improve the MLP? (train + validation rows only)

    python -m experiments.rule_features

Part 1 checks the rules of the dataset description against the labels and tests whether TWF and RNF look random.
Part 2 adds strain_ratio, power_out, heat_risk and wear_200 to the 11 inputs and re-measures the final MLP settings on the
10 Stratified 5-Fold passes of experiments.wider_search, as one model and as 5 averaged models. Random Forest gets the
same inputs. Thresholds come from out-of-fold predictions with the 10:1 cost. Writes results/rule_features.json.

power_out, heat_risk and strain_ratio are the rules that generated the labels of this synthetic dataset, so a gain
here shows that the rules are known, not that the MLP learned more from the sensors.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.feature_search import fit_mlp, load
from experiments.repeated_cv import GRID
from experiments.run_experiments import _init_worker
from experiments.wider_search import FOLDS, MEMBERS, STAGE2_PASSES, mean_of, score_pass
from src.data import RULE_COLS, SENSOR_COLS, TARGET, rule_features, split_raw
from train_final import COST_FN, COST_FP, MLP11

ROOT = Path(__file__).resolve().parents[1]
CAUSES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SETS = {"base": [], "strain_ratio": RULE_COLS[:1], "all4": RULE_COLS}
WORKERS, PERMUTATIONS = 14, 200


def rows() -> pd.DataFrame:
    """Train + validation rows, in the same order as feature_search.load(). The test rows are dropped here."""
    tr, va, _ = split_raw()
    return pd.concat([tr, va], ignore_index=True)


def shuffle_test(X: pd.DataFrame, y: np.ndarray) -> dict:
    """Cross-validated ROC-AUC of y, compared with the same model on shuffled labels (one-sided p-value)."""
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
    rng = np.random.default_rng(0)

    def auc(model, target):
        return roc_auc_score(target, cross_val_predict(model, X.values, target, cv=cv, method="predict_proba")[:, 1])

    out = {}
    for name, model in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                        ("forest", RandomForestClassifier(100, min_samples_leaf=5, random_state=0, n_jobs=8))):
        real = auc(model, y)
        null = np.array([auc(model, rng.permutation(y)) for _ in range(PERMUTATIONS)])
        out[name] = {"auc": real, "shuffled_mean": null.mean(), "shuffled_95pct": np.quantile(null, 0.95),
                     "p": (1 + (null >= real).sum()) / (1 + PERMUTATIONS)}
    return out


def check_rules(d: pd.DataFrame) -> dict:
    f, y = rule_features(d), d[TARGET].values == 1
    rules = {"HDF": f["heat_risk"] == 1, "PWF": f["power_out"] == 1, "OSF": f["strain_ratio"] > 1}
    out = {"rows": len(d), "failures": int(y.sum()), "rules": {
        k: {"labelled": int(d[k].sum()), "rule_true": int(r.sum()), "both": int((r & (d[k] == 1)).sum())}
        for k, r in rules.items()}}
    any_rule = np.logical_or.reduce([r.values for r in rules.values()])
    left = d[~any_rule & y]
    out["rules_alone"] = {"caught": int((any_rule & y).sum()), "fn": len(left), "fp": int((any_rule & ~y).sum()),
                          "missed_twf": int(left["TWF"].sum()), "missed_no_cause": int((left[CAUSES].sum(axis=1) == 0).sum())}
    wear, sensors = d["Tool wear [min]"], d[SENSOR_COLS].assign(H=d["Type"] == "H", L=d["Type"] == "L").astype(float)
    twf = d["TWF"].values
    window = (wear >= 200).values
    bins = pd.cut(wear[window], [199, 209, 219, 229, 239, 260])
    out["TWF"] = {"n": int(twf.sum()), "wear_min": int(wear[twf == 1].min()), "wear_max": int(wear[twf == 1].max()),
                  "rows_wear_200_plus": int(window.sum()), "failed_there": int(twf[window].sum()),
                  "by_wear": {str(k): [int(g.sum()), len(g)]
                              for k, g in pd.Series(twf[window]).groupby(bins.values, observed=True)},
                  "predictable_in_window": shuffle_test(sensors[window], twf[window])}
    rnf = d["RNF"].values
    out["RNF"] = {"n": int(rnf.sum()), "labelled_as_failure": int((y & (rnf == 1)).sum()),
                  "predictable": shuffle_test(sensors, rnf)}
    out["failures_without_cause"] = int((y & (d[CAUSES].sum(axis=1) == 0).values).sum())
    return out


def run_fold(kind: str, feats: str, seed: int, split_seed: int, fold: int) -> np.ndarray:
    X, y, _ = load()
    if SETS[feats]:
        X = np.c_[X, rule_features(rows())[SETS[feats]].values]
    tr, va = list(StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(X, y))[fold]
    sc = StandardScaler().fit(X[tr])
    X_tr, X_va = (sc.transform(X[i]).astype(np.float32) for i in (tr, va))
    if kind == "rf":
        return RandomForestClassifier(300, random_state=seed).fit(X_tr, y[tr]).predict_proba(X_va)[:, 1]
    return fit_mlp(replace(MLP11, seed=seed), False, X_tr, y[tr], X_va, y[va])


def call(job):
    return run_fold(*job)


def folds_of(y: np.ndarray, split_seed: int) -> list[np.ndarray]:
    return [va for _, va in StratifiedKFold(FOLDS, shuffle=True, random_state=split_seed).split(y, y)]


def oof_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Cheapest threshold over all out-of-fold predictions (proba: one row per pass); ties take the highest."""
    costs = [((proba < t) & (y == 1)).sum() * COST_FN + ((proba >= t) & (y == 0)).sum() * COST_FP for t in GRID]
    return float(GRID[np.where(np.array(costs) == min(costs))[0][-1]])


def main():
    t0 = time.time()
    d = rows()
    _, y, _ = load()
    assert (d[TARGET].values == y).all(), "row order differs"
    out = {"part1": check_rules(d)}
    print(json.dumps(out["part1"], indent=1, default=float), f"\n{time.time() - t0:.0f}s", flush=True)

    plans = [("mlp", f, MEMBERS) for f in SETS] + [("rf", f, 1) for f in SETS]
    jobs = [(kind, f, s * 10 + m, s, fold) for kind, f, members in plans for s in STAGE2_PASSES
            for m in range(members) for fold in range(FOLDS)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as ex:
        done = iter(list(ex.map(call, jobs)))
    out["part2"] = {}
    for kind, f, members in plans:
        oof = np.empty((len(STAGE2_PASSES), members, len(y)))
        for i, s in enumerate(STAGE2_PASSES):
            for m in range(members):
                for va in folds_of(y, s):
                    oof[i, m, va] = next(done)

        def passes(p):  # p: one row of out-of-fold probabilities per pass
            return [score_pass([(y[va], row[va]) for va in folds_of(y, s)]) for s, row in zip(STAGE2_PASSES, p)]

        views = {"single": [mean_of(list(c)) for c in zip(*(passes(oof[:, m]) for m in range(members)))]}
        if members > 1:
            views["average5"] = passes(oof.mean(axis=1))
        res = {}
        for view, per_pass in views.items():
            p = oof.mean(axis=1) if view == "average5" else oof.reshape(-1, len(y))
            t = oof_threshold(y, p)
            alarm = p >= t
            causes = {c: [float((~alarm[:, (d[c] == 1) & (y == 1)]).sum(axis=1).mean()), int(((d[c] == 1) & (y == 1)).sum())]
                      for c in CAUSES}
            res[view] = {"mean": mean_of(per_pass), "passes": per_pass, "oof_threshold": t,
                         "at_oof_threshold": {"fn": float((~alarm & (y == 1)).sum(axis=1).mean()),
                                              "fp": float((alarm & (y == 0)).sum(axis=1).mean())},
                         "missed_by_cause": causes}
        out["part2"][f"{kind} {f}"] = res
    (ROOT / "results" / "rule_features.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    ref = out["part2"]["mlp base"]["single"]["passes"]
    for name, res in out["part2"].items():
        for view, r in res.items():
            wins = sum(a["cost"] < b["cost"] for a, b in zip(r["passes"], ref))
            print(f"{name:17s} {view:9s}", {k: round(v, 4 if k == "pr_auc" else 1) for k, v in r["mean"].items()},
                  "t", r["oof_threshold"], "wins", wins, {k: round(v[0], 1) for k, v in r["missed_by_cause"].items()})
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
