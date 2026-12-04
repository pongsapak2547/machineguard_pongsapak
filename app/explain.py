"""Exact Shapley values of one machine: how much each input pushes the model's log-odds up or down.

Same method and background as experiments/explain_model.py (100 random training machines, seed 42), written with numpy
so the web app does not need the shap package. The values explain the model, they do not prove what breaks a machine.
"""
from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd
import torch

from src.data import TYPE_COLS, build_features

from . import predictor as pm

N_BACKGROUND, BACKGROUND_SEED = 100, 42


def _scaled(df: pd.DataFrame) -> np.ndarray:
    return pm.SCALER.transform(build_features(df, pm.CFG["engineered"]).values).astype(np.float32)


_N = len(pm.META["features"])
_rng = np.random.default_rng(BACKGROUND_SEED)
BACKGROUND = _scaled(pm.TRAIN)[_rng.choice(len(pm.TRAIN), N_BACKGROUND, replace=False)]
SUBSETS = (np.arange(2 ** _N)[:, None] >> np.arange(_N) & 1).astype(bool)  # every combination of known inputs
_join = np.array([factorial(k) * factorial(_N - k - 1) / factorial(_N) for k in range(_N)] + [0.0])
_size = SUBSETS.sum(axis=1)
WEIGHTS = np.where(SUBSETS, _join[_size - 1][:, None], -_join[_size][:, None]).T  # Shapley formula as one matrix


def explain(row: dict) -> dict:
    """Contribution of every input, largest first; base + all contributions = the log-odds of this machine."""
    frame = pd.DataFrame([row])
    mixed = np.where(SUBSETS[:, None, :], _scaled(frame)[0], BACKGROUND).astype(np.float32)
    with torch.no_grad():
        log_odds = pm.MODEL(torch.from_numpy(mixed.reshape(-1, _N))).numpy().astype(float)
    value = log_odds.reshape(len(SUBSETS), N_BACKGROUND).mean(axis=1)
    contribution = dict(zip(pm.META["features"], WEIGHTS @ value))
    raw = build_features(frame, pm.CFG["engineered"]).iloc[0]
    factors = [{"feature": f, "value": float(raw[f]), "shap": float(v)} for f, v in contribution.items() if f not in TYPE_COLS]
    factors.append({"feature": "Type", "value": row["Type"], "shap": float(sum(contribution[c] for c in TYPE_COLS))})
    return {"base": float(value[0]), "log_odds": float(value[-1]), "factors": sorted(factors, key=lambda f: -abs(f["shap"]))}
