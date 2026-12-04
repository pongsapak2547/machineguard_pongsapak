"""Export the deployed model to ONNX and int8, then check that predictions, size and speed hold up.

    pip install -r requirements-analysis.txt
    python -m experiments.export_onnx

The ONNX model takes the same 11 scaled features as model.pt and returns the failure probability.
Writes models/model.onnx, models/model_int8.onnx and results/onnx.json. The web app keeps using model.pt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from experiments.extra_analysis import load_deployed
from src.data import make_splits
from src.train import metrics_at
from train_final import cost

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
WARMUP, REPEATS = 200, 5000


class Probability(nn.Module):
    """The trained network followed by a sigmoid, so the ONNX file returns a probability."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def median_latency_us(predict, row: np.ndarray) -> float:
    times = []
    for i in range(WARMUP + REPEATS):
        t = time.perf_counter()
        predict(row)
        if i >= WARMUP:
            times.append(time.perf_counter() - t)
    return float(np.median(times) * 1e6)


def onnx_predictor(path: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, {"features": x})[0]


def main():
    torch.set_num_threads(1)
    model, meta = load_deployed()
    s = make_splits(engineered=True)
    plain, int8 = MODELS / "model.onnx", MODELS / "model_int8.onnx"
    torch.onnx.export(Probability(model.net).eval(), (torch.from_numpy(s.X_test[:2]),), str(plain),
                      input_names=["features"], output_names=["probability"],
                      dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}}, dynamo=False)
    quantize_dynamic(str(plain), str(int8), weight_type=QuantType.QInt8)

    versions = [("PyTorch", MODELS / "model.pt", lambda x: model.predict_proba(torch.from_numpy(x)).numpy()),
                ("ONNX float32", plain, onnx_predictor(plain)), ("ONNX int8", int8, onnx_predictor(int8))]
    reference, threshold, rows = versions[0][2](s.X_test), float(meta["threshold"]), []
    for name, path, predict in versions:
        p = predict(s.X_test)
        m = metrics_at(s.y_test, p, threshold)
        rows.append({"model": name, "file": path.name, "bytes": path.stat().st_size, "tp": m["tp"], "fn": m["fn"],
                     "fp": m["fp"], "cost": cost(m), "pr_auc": m["pr_auc"],
                     "max_probability_gap": float(np.abs(p - reference).max()),
                     "changed_alerts": int(((p >= threshold) != (reference >= threshold)).sum()),
                     "latency_us": median_latency_us(predict, s.X_test[:1])})
    path = ROOT / "results" / "onnx.json"
    path.write_text(json.dumps({"threshold": threshold, "latency": "median of 5000 single-machine predictions, 1 CPU thread",
                                "rows": rows}, indent=1), encoding="utf-8")
    print("saved", path)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
