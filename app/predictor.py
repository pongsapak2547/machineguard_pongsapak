"""Load the trained model once and turn raw machine rows into failure probabilities."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data import SENSOR_COLS, TARGET, build_features, split_raw
from src.model import MLP, count_params
from src.rules import RISK, WEAR_MAX, check, measure

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("XENU_MODEL_DIR", ROOT / "models"))


def _read_json(name: str) -> dict | None:
    path = MODEL_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


META = _read_json("model_meta.json")
SUMMARY = _read_json("summary.json")
ANALYSIS = _read_json("analysis.json")
CFG = META["config"]
THRESHOLD = float(META["threshold"])
COST = META["cost"]

# form field -> (dataset column, lowest accepted value, highest accepted value)
FIELDS = {
    "air_temp": ("Air temperature [K]", 294.0, 306.0),
    "process_temp": ("Process temperature [K]", 304.0, 315.0),
    "rpm": ("Rotational speed [rpm]", 1100.0, 2900.0),
    "torque": ("Torque [Nm]", 0.0, 80.0),
    "tool_wear": ("Tool wear [min]", 0.0, 255.0),
}
PRESET_NAMES = {"HDF": "ระบายความร้อนไม่ทัน", "PWF": "กำลังผิดปกติ", "OSF": "รับแรงเกินพิกัด", "TWF": "เครื่องมือสึกจนหัก"}

MODEL = MLP(len(META["features"]), tuple(CFG["hidden"]), CFG["dropout"], CFG["batch_norm"])
MODEL.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu"))
MODEL.eval()
N_PARAMS = count_params(MODEL)
SCALER = joblib.load(MODEL_DIR / "scaler.joblib")


def model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The inputs of the deployed model, before scaling."""
    return build_features(df, CFG["engineered"], CFG["rules"])


def scaled_inputs(df: pd.DataFrame) -> np.ndarray:
    return SCALER.transform(model_inputs(df).values).astype(np.float32)


_probe = pd.DataFrame([{"Type": "L", **{c: 0.0 for c in SENSOR_COLS}}])
if list(model_inputs(_probe).columns) != META["features"]:
    raise RuntimeError("feature order in model_meta.json does not match src.data.build_features")

TRAIN, VAL, TEST = split_raw()
NORMAL_RANGE = {k: [float(TRAIN[c].quantile(q)) for q in (0.05, 0.95)] for k, (c, _, _) in FIELDS.items()}
TRAIN_RANGE = {k: [float(TRAIN[c].min()), float(TRAIN[c].max())] for k, (c, _, _) in FIELDS.items()}


# why the tool-change rule starts at WEAR_MAX: counted on train + validation, never on the test set
_seen = pd.concat([TRAIN, VAL])
_worn = _seen["Tool wear [min]"] >= WEAR_MAX
WEAR_RULE = {"limit": WEAR_MAX, "machines": int(_worn.sum()), "wear_failures": int(_seen["TWF"].sum()),
             "wear_failures_covered": int(_seen.loc[_worn, "TWF"].sum())}


def predict_frame(df: pd.DataFrame) -> np.ndarray:
    """Failure probability of every row of a raw-format frame."""
    return MODEL.predict_proba(torch.from_numpy(scaled_inputs(df))).numpy()


def frame_to_rows(df: pd.DataFrame) -> list[dict]:
    """Predict a frame and convert it to the JSON rows used by the batch page."""
    id_col = next((c for c in ("Product ID", "UDI") if c in df.columns), None)
    has_label = TARGET in df.columns
    return [
        {
            "id": str(r[id_col]) if id_col else str(i),
            "type": r["Type"],
            **{key: float(r[col]) for key, (col, _, _) in FIELDS.items()},
            "probability": round(float(p), 5),
            "over_limit": [k for k, status in check(measure(r)).items() if status == RISK],
            "actual": int(r[TARGET]) if has_label else None,
        }
        for i, (r, p) in enumerate(zip(df.to_dict("records"), predict_frame(df)), start=1)
    ]


def build_presets() -> list[dict]:
    """Example machines from the test set: the one with the median probability of each group, not the best case."""
    test = TEST.assign(_p=predict_frame(TEST))
    groups = [("normal", "เครื่องปกติ", (test[TARGET] == 0) & (test["Tool wear [min]"] < 100))]
    groups += [(code, name, test[code] == 1) for code, name in PRESET_NAMES.items()]
    presets = []
    for code, name, mask in groups:
        group = test[mask].sort_values("_p")
        if group.empty:
            continue
        r = group.iloc[(len(group) - 1) // 2]
        presets.append({"code": code, "name": name, "id": r["Product ID"], "actual": int(r[TARGET]), "type": r["Type"],
                        **{key: float(r[col]) for key, (col, _, _) in FIELDS.items()}})
    return presets


PRESETS = build_presets()
