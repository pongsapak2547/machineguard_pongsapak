"""Judge the three life-prediction models by the rules fixed before the LSTM result was known, and draw the figure.

    python extension_lstm/judge.py           # round 1
    python extension_lstm/judge.py _round2   # round 2, same rules

Reads results/rul<round>.json (no training) and writes results/verdict<round>.json and results/rul_prediction<round>.png.
  1. RMSE lower than mlp_latest in all 5 seeds
  2. the 95% bootstrap interval of the RMSE difference (100 test engines resampled) does not contain 0
  3. maintenance levels: P1 = 30 cycles or fewer predicted, P2 = 31-60, P3 = more
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
PAIRS = [("mlp_window", "mlp_latest"), ("lstm_window", "mlp_latest"), ("lstm_window", "mlp_window")]
N_BOOT, BOOT_SEED, P1, P2, COST_MISS = 10_000, 2026, 30, 60, 10


def name(kind: str, model: dict) -> str:
    if kind == "mlp_latest":
        return "MLP, newest cycle only"
    return f"{kind.split('_')[0].upper()}, last {model.get('config', {}).get('window', 30)} cycles"


def rmse(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred - true) ** 2).mean(axis=-1))


def main(suffix: str = ""):
    data = json.loads((RES / f"rul{suffix}.json").read_text(encoding="utf-8"))
    true = np.array(data["true_rul"])
    pred = {k: np.array(m["test_predictions"]) for k, m in data["models"].items()}  # (seed, engine)
    idx = np.random.default_rng(BOOT_SEED).integers(len(true), size=(N_BOOT, len(true)))
    boot = {k: np.mean([rmse(p[idx], true[idx]) for p in seeds], axis=0) for k, seeds in pred.items()}

    out = {"comparisons": [], "levels": {}, "alerts": {}}
    for a, b in PAIRS:
        diff = rmse(pred[a], true) - rmse(pred[b], true)
        lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        out["comparisons"].append({"model": a, "against": b, "rmse_diff": float(diff.mean()), "ci95": [float(lo), float(hi)],
                                   "better_seeds": int((diff < 0).sum()), "seeds": len(diff)})
    for k, seeds in pred.items():
        near, alarm = true <= P1, seeds <= P1
        missed, false = (near & ~alarm).sum(axis=1), (~near & alarm).sum(axis=1)
        out["alerts"][k] = {"due": int(near.sum()), "caught": (near & alarm).sum(axis=1).tolist(), "missed": missed.tolist(),
                            "false_alarms": false.tolist(), "cost_mean": float((missed * COST_MISS + false).mean())}
        level = np.where(seeds <= P1, 1, np.where(seeds <= P2, 2, 3))
        out["levels"][k] = {f"P{n}": {"engines_mean": float((level == n).sum(axis=1).mean()),
                                      "true_le_30_mean": float(((level == n) & near).sum(axis=1).mean()),
                                      "true_le_60_mean": float(((level == n) & (true <= P2)).sum(axis=1).mean())}
                            for n in (1, 2, 3)}
    (RES / f"verdict{suffix}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c in out["comparisons"]:
        print(c)
    for k in pred:
        print(k, out["alerts"][k], out["levels"][k])

    ink, grid = "#52514e", "#e6e5e0"
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": grid,
                         "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.grid": True, "grid.color": grid, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
    order = np.argsort(-true)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, (k, seeds) in zip(axes, pred.items()):
        s = data["models"][k]["summary"]
        ax.plot(true[order], color="#0b0b0b", linewidth=1.8, label="True cycles left")
        ax.plot(seeds.mean(axis=0)[order], "o", color="#2a78d6", markersize=5, markeredgecolor="#fcfcfb",
                label="Predicted (mean of 5 seeds)")
        ax.axhline(P1, color="#eb6834", linestyle="--", linewidth=1.2, label="P1 limit (30 cycles)")
        ax.set_title(f"{name(k, data['models'][k])}\nRMSE {s['rmse']['mean']:.1f}, MAE {s['mae']['mean']:.1f} cycles",
                     fontsize=11, weight="bold")
        ax.set_xlabel("100 test engines, longest life left first")
    axes[0].set_ylabel("Cycles left (RUL)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncols=3, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RES / f"rul_prediction{suffix}.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:])
