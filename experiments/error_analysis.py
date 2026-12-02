"""Error analysis of the deployed model on the TEST set at its threshold.
Adds an "errors" block to models/analysis.json; every number comes from the model and the data.
TWF-RNF are used here for analysis only (they are never model inputs).

    python -m experiments.error_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data import TARGET, make_splits, split_raw
from src.model import MLP
from src.rules import OK, check, measure

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def physics(r) -> dict:
    """Physical quantities of one machine and the mechanisms that are near or beyond their limit."""
    m = measure(r)
    flags = [{"key": k, "status": status} for k, status in check(m).items() if status != OK]
    return {"temp_diff": round(m["temp_diff"], 2), "power": round(m["power"], 1), "strain": round(m["strain"], 1),
            "strain_limit": m["strain_limit"], "flags": flags}


def row_out(r, p) -> dict:
    return {
        "id": r["Product ID"], "type": r["Type"],
        "air_temp": float(r["Air temperature [K]"]), "process_temp": float(r["Process temperature [K]"]),
        "rpm": float(r["Rotational speed [rpm]"]), "torque": float(r["Torque [Nm]"]),
        "tool_wear": float(r["Tool wear [min]"]), "probability": round(float(p), 5),
        "actual": int(r[TARGET]), "failure_types": [t for t in TYPES if int(r[t]) == 1],
        **physics(r),
    }


def main():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    thr = float(meta["threshold"])
    model = MLP(len(meta["features"]), tuple(cfg["hidden"]), cfg["dropout"], cfg["batch_norm"])
    model.load_state_dict(torch.load(MODELS / "model.pt", map_location="cpu"))
    model.eval()
    s = make_splits(engineered=True)
    with torch.no_grad():
        p = model.predict_proba(torch.from_numpy(s.X_test)).numpy()
    _, _, test = split_raw()
    test = test.reset_index(drop=True)
    assert np.array_equal(test[TARGET].values.astype(np.float32), s.y_test), "test rows out of order"

    fail = test[TARGET].values == 1
    alert = p >= thr
    miss_idx = np.where(fail & ~alert)[0]
    fp_idx = np.where(~fail & alert)[0]
    misses = sorted((row_out(test.iloc[i], p[i]) for i in miss_idx), key=lambda r: -r["probability"])
    fps_all = [row_out(test.iloc[i], p[i]) for i in fp_idx]
    top_fp = sorted(fps_all, key=lambda r: -r["probability"])[:5]

    miss_types = {t: sum(t in r["failure_types"] for r in misses) for t in TYPES}
    type_totals = {t: int((fail & (test[t].values == 1)).sum()) for t in TYPES}
    fp_flag_counts = {}
    for r in fps_all:
        for f in r["flags"]:
            key = f"{f['key']}:{f['status']}"
            fp_flag_counts[key] = fp_flag_counts.get(key, 0) + 1
    fp_with_flag = sum(1 for r in fps_all if r["flags"])
    fp_wear = [r["tool_wear"] for r in fps_all]

    out = {
        "threshold": thr,
        "n_failures": int(fail.sum()), "n_alerts": int(alert.sum()),
        "misses": misses, "top_false_alarms": top_fp,
        "n_false_alarms": len(fps_all),
        "miss_types": miss_types, "type_totals": type_totals,
        "false_alarm_flag_counts": fp_flag_counts,
        "false_alarms_with_any_flag": fp_with_flag,
        "false_alarm_tool_wear": {"min": min(fp_wear), "median": float(np.median(fp_wear)), "max": max(fp_wear)} if fp_wear else None,
        "miss_prob_max": max((r["probability"] for r in misses), default=None),
        "miss_wear_min": min((r["tool_wear"] for r in misses), default=None),
        "miss_only_wear_flag": sum(1 for r in misses if r["flags"] and all(f["key"] == "wear" for f in r["flags"])),
        "near_threshold_misses": [{"id": r["id"], "probability": r["probability"], "failure_types": r["failure_types"]}
                                  for r in misses if r["probability"] >= 0.9 * thr],
        "false_alarm_wear_ge_200": sum(1 for r in fps_all if r["tool_wear"] >= 200),
        "twf_miss_prob_max": max((r["probability"] for r in misses if r["failure_types"] == ["TWF"]), default=None),
    }
    path = MODELS / "analysis.json"
    an = json.loads(path.read_text(encoding="utf-8"))
    an["errors"] = out
    path.write_text(json.dumps(an, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("misses", "top_false_alarms")}, ensure_ascii=False, indent=1))
    print("MISSES")
    for r in misses:
        print(r["id"], r["type"], r["air_temp"], r["process_temp"], r["rpm"], r["torque"], r["tool_wear"], r["probability"], r["failure_types"], r["flags"])
    print("TOP FP")
    for r in top_fp:
        print(r["id"], r["type"], r["air_temp"], r["process_temp"], r["rpm"], r["torque"], r["tool_wear"], r["probability"], r["flags"])


if __name__ == "__main__":
    main()
