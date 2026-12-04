"""Figures 1-2 of the Word report (TH Sarabun New). Numbers are read from results/*.json and models/analysis.json.

    python -m experiments.report_figure
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT_DIRS = [Path(os.environ.get("WINDIR", "")) / "Fonts",
             Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"]
for f in (d / name for d in FONT_DIRS for name in ("THSarabunNew.ttf", "THSarabunNew Bold.ttf")):
    if f.exists():
        font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "TH Sarabun New", "font.size": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04})

p1 = json.loads((ROOT / "results" / "phase1.json").read_text())
an = json.loads((ROOT / "models" / "analysis.json").read_text(encoding="utf-8"))


def pr(group, label):
    it = next(i for i in p1[group] if i["label"] == label)
    return it["summary"]["pr_auc"]["mean"]


base = pr("features", "8 features (raw)")
rows = [
    ("SGD lr 0.01", pr("optimizer", "SGD lr 0.01")),
    ("SGD+Momentum lr 0.01", pr("optimizer", "SGD+Momentum 0.9 lr 0.01")),
    ("Adam lr 0.01", pr("learning_rate", "Adam lr 0.01")),
    ("Cosine scheduler (lr 0.003)", pr("scheduler", "Cosine annealing")),
    ("Batch 16", pr("batch_size", "Batch 16")),
    ("Batch 256", pr("batch_size", "Batch 256")),
    ("Dropout 0.2", pr("regularization", "Dropout 0.2")),
    ("BatchNorm", pr("regularization", "Batch Normalization")),
    ("Early Stopping", pr("regularization", "Early Stopping (patience 20)")),
    ("Hidden 128-64", pr("architecture", "128-64")),
    ("Class weight", pr("class_weight", "Class weight (balanced)")),
    ("Feature engineering", pr("features", "11 features (+ engineered)")),
    ("MLP 64-32 (11 features)", next(r["pr_auc_mean"] for r in an["combos"] if r["key"] == "b")),
    ("โมเดลสุดท้าย (15 features)",
     json.loads((ROOT / "models" / "summary.json").read_text(encoding="utf-8"))["journey"][-1]["pr_auc"]),
]
hl = {"MLP 64-32 (11 features)", "โมเดลสุดท้าย (15 features)"}

fig, ax = plt.subplots(figsize=(7.0, 3.7))
y = list(range(len(rows)))[::-1]
for yi, (name, v) in zip(y, rows):
    ax.barh(yi, v, height=0.62, color="#2F5D8A" if name in hl else "#B8B8B8", zorder=2)
    ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=13, fontweight="bold" if name in hl else "normal", zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
ax.axvline(base, ymax=0.95, color="#333333", linestyle="--", linewidth=1, zorder=1)
ax.text(base, len(rows) - 0.35, f"Baseline {base:.3f}", ha="center", fontsize=13)
ax.set_yticks(y, [n for n, _ in rows])
for lbl in ax.get_yticklabels():
    lbl.set_verticalalignment("center")
    if lbl.get_text() in hl:
        lbl.set_fontweight("bold")
ax.set_xlim(0, 1.0)
ax.set_xlabel("Validation PR-AUC (ค่าเฉลี่ย 5 seeds)")
ax.tick_params(axis="y", length=0)
fig.tight_layout()
out = ROOT / "figures" / "report_fig1_tuning.png"
fig.savefig(out)
print("saved", out, "baseline", round(base, 3))

fin = json.loads((ROOT / "results" / "final.json").read_text())
lc = an["learning_curve"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, key, title in [(axes[0], "baseline", "ก่อน Tuning: Baseline"), (axes[1], "final", "หลัง Tuning: โมเดลสุดท้าย")]:
    h = fin["history"][key]
    ep = range(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], color="#9A9A9A", linewidth=1.4, label="Train loss")
    ax.plot(ep, h["val_loss"], color="#1F1F1F", linewidth=1.4, label="Validation loss")
    b = min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i])
    ax.scatter([b + 1], [h["val_loss"][b]], s=18, color="#2F5D8A", zorder=3)
    ax.annotate(f"ต่ำสุด {h['val_loss'][b]:.4f} (epoch {b + 1})", (b + 1, h["val_loss"][b]), xytext=(0, 16),
                textcoords="offset points", ha="center", fontsize=12, color="#2F5D8A")
    if key == "final":
        ax.axvline(lc["stopped_epoch"], color="#555555", linestyle=":", linewidth=1)
        ax.text(lc["stopped_epoch"] - 1, 0.12, f"Early Stopping\nหยุด epoch {lc['stopped_epoch']}",
                ha="right", fontsize=12, color="#555555")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 0.2)
axes[0].set_ylabel("BCE loss")
axes[0].legend(fontsize=12, frameon=False, loc="upper right")
fig.tight_layout()
out2 = ROOT / "figures" / "report_fig2_loss.png"
fig.savefig(out2)
print("saved", out2)
