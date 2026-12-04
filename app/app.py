"""Xenu Machine Guard web app (Flask).

    python -m app.app        ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.data import TARGET

from . import predictor as pm
from .explain import explain
from .indicators import indicators
from .validation import MAX_UPLOAD_MB, InputError, parse_csv, parse_machine

WHATIF_POINTS = 121

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.json.ensure_ascii = False
app.json.sort_keys = False


@app.errorhandler(InputError)
def input_error(e: InputError):
    return jsonify({"errors": e.messages}), 400


@app.errorhandler(413)
def file_too_large(_):
    return jsonify({"errors": [f"ไฟล์ใหญ่เกิน {MAX_UPLOAD_MB} MB กรุณาแบ่งไฟล์ให้เล็กลง"]}), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def info():
    """Everything the page shows about the model; all numbers are read from models/ and the data."""
    return jsonify({
        "threshold": pm.THRESHOLD,
        "cost": pm.COST,
        "config": pm.CFG,
        "params": pm.N_PARAMS,
        "features": pm.META["features"],
        "test_metrics": pm.META["test_metrics"],
        "presets": pm.PRESETS,
        "fields": {key: {"label": col, "min": lo, "max": hi, "normal": pm.NORMAL_RANGE[key], "train": pm.TRAIN_RANGE[key]}
                   for key, (col, lo, hi) in pm.FIELDS.items()},
        "summary": pm.SUMMARY,
        "analysis": pm.ANALYSIS,
        "max_upload_mb": MAX_UPLOAD_MB,
        "wear_rule": pm.WEAR_RULE,
        "data": {"train": len(pm.TRAIN), "test": len(pm.TEST), "test_failures": int(pm.TEST[TARGET].sum())},
    })


@app.post("/api/predict")
def predict():
    """Failure probability of one machine and the physical indicators that explain it."""
    row = parse_machine(request.get_json(silent=True))
    start = time.perf_counter()
    p = float(pm.predict_frame(pd.DataFrame([row]))[0])
    latency_ms = (time.perf_counter() - start) * 1000
    return jsonify({"probability": p, "threshold": pm.THRESHOLD, "alert": p >= pm.THRESHOLD,
                    "indicators": indicators(row), "latency_ms": round(latency_ms, 2)})


@app.post("/api/explain")
def explain_machine():
    """SHAP values of one machine: which inputs push the model's answer up or down."""
    return jsonify(explain(parse_machine(request.get_json(silent=True))))


@app.post("/api/whatif")
def whatif():
    """Probability curve when one sensor changes and the others stay the same."""
    payload = request.get_json(silent=True)
    variable = str(payload.get("variable")) if isinstance(payload, dict) else None
    if variable not in pm.FIELDS:
        raise InputError("ตัวแปรไม่ถูกต้อง")
    row = parse_machine(payload)
    col, lo, hi = pm.FIELDS[variable]
    xs = np.linspace(lo, hi, WHATIF_POINTS)
    curve = pm.predict_frame(pd.DataFrame([row] * len(xs)).assign(**{col: xs}))
    return jsonify({"variable": variable, "x": xs.round(3).tolist(), "p": curve.astype(float).round(5).tolist(),
                    "current": row[col], "threshold": pm.THRESHOLD})


@app.get("/api/sample")
def sample():
    """Predictions for the 1,500 test machines."""
    return jsonify({"source": "ชุดทดสอบ AI4I (เครื่องที่โมเดลไม่เคยเห็น)", "rows": pm.frame_to_rows(pm.TEST)})


@app.post("/api/batch")
def batch():
    """Predictions for an uploaded CSV with the AI4I columns."""
    file = request.files.get("file")
    if file is None or not file.filename:
        raise InputError("กรุณาเลือกไฟล์ CSV")
    df, skipped = parse_csv(file.read())
    return jsonify({"source": file.filename, "skipped": skipped, "rows": pm.frame_to_rows(df)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
