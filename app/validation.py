"""Check user input (form values and CSV files) before it reaches the model."""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

from src.data import SENSOR_COLS, TARGET

from .predictor import FIELDS

GRADES = ("L", "M", "H")
MAX_UPLOAD_MB = 5
MAX_UPLOAD_ROWS = 20000


class InputError(ValueError):
    """Invalid user input; `messages` is shown on the page."""

    def __init__(self, *messages: str):
        super().__init__("; ".join(messages))
        self.messages = list(messages)


def parse_machine(payload: object) -> dict:
    """Form values -> one raw-format row. Reports every problem at once."""
    payload = payload if isinstance(payload, dict) else {}
    errors = []
    row = {"Type": str(payload.get("type", "")).upper()}
    if row["Type"] not in GRADES:
        errors.append("เกรดสินค้าต้องเป็น L, M หรือ H")
    for key, (col, lo, hi) in FIELDS.items():
        try:
            value = float(payload.get(key))
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            errors.append(f"{col}: ต้องเป็นตัวเลข")
        elif not lo <= value <= hi:
            errors.append(f"{col}: ควรอยู่ระหว่าง {lo:g}–{hi:g}")
        row[col] = value
    if errors:
        raise InputError(*errors)
    return row


def _read_csv(raw: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp874"):  # cp874 = CSV saved by Thai Excel
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except ValueError:  # not a CSV, or an empty file
            break
    raise InputError("อ่านไฟล์ไม่ได้ กรุณาใช้ไฟล์ CSV")


def parse_csv(raw: bytes) -> tuple[pd.DataFrame, int]:
    """CSV bytes -> (usable rows, number of skipped rows)."""
    df = _read_csv(raw)
    missing = [c for c in ["Type", *SENSOR_COLS] if c not in df.columns]
    if missing:
        raise InputError(f"ไม่พบคอลัมน์: {', '.join(missing)}")
    if not 1 <= len(df) <= MAX_UPLOAD_ROWS:
        raise InputError(f"จำนวนแถวต้องอยู่ระหว่าง 1–{MAX_UPLOAD_ROWS:,}")

    df["Type"] = df["Type"].astype(str).str.upper().str.strip()
    df[SENSOR_COLS] = df[SENSOR_COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    usable = df["Type"].isin(GRADES) & df[SENSOR_COLS].notna().all(axis=1)
    for col, lo, hi in FIELDS.values():  # same limits as the single-machine form
        usable &= df[col].between(lo, hi)
    skipped = int((~usable).sum())
    df = df[usable].reset_index(drop=True)
    if df.empty:
        raise InputError("ไม่มีแถวที่ข้อมูลครบถ้วน")

    if TARGET in df.columns:
        label = pd.to_numeric(df[TARGET], errors="coerce")
        if label.isin([0, 1]).all():
            df[TARGET] = label.astype(int)
        else:  # incomplete labels would give a wrong recall, so treat the file as unlabelled
            df = df.drop(columns=TARGET)
    return df, skipped
