"""SHAP values of one machine: how much each input pushes the model's log-odds up or down.

Same method and background as experiments/explain_model.py (100 random training machines, seed 42).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.shapley import ExactShapley, input_groups

from . import predictor as pm

N_BACKGROUND, BACKGROUND_SEED = 100, 42

_rng = np.random.default_rng(BACKGROUND_SEED)
EXPLAINER = ExactShapley(pm.MODEL, pm.scaled_inputs(pm.TRAIN)[_rng.choice(len(pm.TRAIN), N_BACKGROUND, replace=False)],
                         input_groups(pm.META["features"]))


def explain(row: dict) -> dict:
    """Contribution of every input, largest first; base + all contributions = the log-odds of this machine."""
    frame = pd.DataFrame([row])
    res = EXPLAINER(pm.scaled_inputs(frame)[0])
    raw = pm.model_inputs(frame).iloc[0]
    factors = [{"feature": f, "value": row["Type"] if f == "Type" else float(raw[f]), "shap": float(v)}
               for f, v in zip(EXPLAINER.names, res["shap"])]
    return {"base": res["base"], "log_odds": res["log_odds"], "factors": sorted(factors, key=lambda f: -abs(f["shap"]))}
