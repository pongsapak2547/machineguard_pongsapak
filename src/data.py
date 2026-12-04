"""Data loading and preprocessing for the AI4I 2020 Predictive Maintenance dataset.

Steps (same as the Week 12 check-in):
  1. Drop UDI, Product ID (row identifiers, no physical meaning)
  2. Drop TWF, HDF, PWF, OSF, RNF (failure-cause columns -> data leakage)
  3. One-hot encode Type (L/M/H)
  4. Stratified 70/15/15 split (train / validation / test)
  5. StandardScaler fitted on the training set only
Optional: physics-based feature engineering (temp diff, power, strain) and inputs built from the documented failure
limits of the machines (strain_ratio, power_out, heat_risk, wear_200).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .rules import HEAT_MIN_DIFF, HEAT_MIN_RPM, POWER_MAX, POWER_MIN, STRAIN_MAX, WEAR_MAX

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"

SENSOR_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TYPE_COLS = ["Type_H", "Type_L", "Type_M"]
ENGINEERED_COLS = ["Temp diff [K]", "Power [W]", "Strain [min*Nm]"]
RULE_COLS = ["strain_ratio", "power_out", "heat_risk", "wear_200"]
TARGET = "Machine failure"
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS = ["UDI", "Product ID"]

SPLIT_SEED = 42


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Physics-motivated features.

    Temp diff : small difference -> heat is not dissipated (heat dissipation failure)
    Power     : torque * angular velocity; too high / too low -> power failure
    Strain    : tool wear * torque; worn tool under high torque -> overstrain failure
    """
    df = df.copy()
    df["Temp diff [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    df["Strain [min*Nm]"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df


def rule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs that use the failure limits of the dataset description (S. Matzka, 2020), from sensor values only."""
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    return pd.DataFrame({
        "strain_ratio": df["Tool wear [min]"] * df["Torque [Nm]"] / df["Type"].map(STRAIN_MAX),
        "power_out": ((power < POWER_MIN) | (power > POWER_MAX)).astype(float),
        "heat_risk": ((diff < HEAT_MIN_DIFF) & (df["Rotational speed [rpm]"] < HEAT_MIN_RPM)).astype(float),
        "wear_200": (df["Tool wear [min]"] >= WEAR_MAX).astype(float),
    })


def build_features(df: pd.DataFrame, engineered: bool, rules: bool = False) -> pd.DataFrame:
    """Turn a raw-format frame (sensor columns + Type) into model features."""
    out = df[SENSOR_COLS].astype(float).copy()
    for t in ("H", "L", "M"):
        out[f"Type_{t}"] = (df["Type"] == t).astype(float)
    if engineered:
        out = add_engineered_features(out)
    if rules:
        out = pd.concat([out, rule_features(df)], axis=1)
    return out


@dataclass
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    features: list[str]


def split_raw(seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70 / 15 / 15 split of the raw rows (all columns kept)."""
    df = load_raw()
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp[TARGET], random_state=seed)
    return tr, va, te


def make_splits(engineered: bool = False, rules: bool = False, seed: int = SPLIT_SEED) -> Splits:
    tr, va, te = split_raw(seed)
    X_tr, X_va, X_te = (build_features(d, engineered, rules) for d in (tr, va, te))
    y_tr, y_va, y_te = (d[TARGET].values.astype(np.float32) for d in (tr, va, te))

    scaler = StandardScaler().fit(X_tr.values)  # fit on train only
    tf = lambda a: scaler.transform(a.values).astype(np.float32)
    return Splits(tf(X_tr), y_tr, tf(X_va), y_va, tf(X_te), y_te, scaler, list(X_tr.columns))


if __name__ == "__main__":
    s = make_splits()
    for name, y in [("train", s.y_train), ("val", s.y_val), ("test", s.y_test)]:
        print(f"{name:5s}: {len(y):5d} rows, failures = {int(y.sum())} ({y.mean():.2%})")
    print("features:", s.features)
