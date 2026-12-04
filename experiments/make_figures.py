"""Build every figure used in the report and slides from results/*.json.

    python -m experiments.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# palette (validated reference categorical order) + neutrals
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MUTED = "#b9b8b2"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
})

p1 = json.loads((RES / "phase1.json").read_text())
p2 = json.loads((RES / "phase2.json").read_text())
fin = json.loads((RES / "final.json").read_text())


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def hbar(ax, items, metric="pr_auc", title="", best=None, xlim=(0.3, 0.85), labels=None):
    """Horizontal bars of mean metric over 5 seeds with ±1 std whiskers; best in blue."""
    names = labels or [it["label"] for it in items]
    means = [it["summary"][metric]["mean"] for it in items]
    stds = [it["summary"][metric]["std"] for it in items]
    if best is None:
        best = max(range(len(means)), key=lambda i: means[i])
    colors = [BLUE if i == best else MUTED for i in range(len(means))]
    y = list(range(len(means)))[::-1]
    ax.barh(y, means, height=0.62, color=colors, xerr=stds,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    ax.set_yticks(y, names)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + s + 0.008, yi, f"{m:.3f}", va="center", fontsize=9, color=INK)
    ax.set_title(title)
    ax.set_xlabel({"pr_auc": "Validation PR-AUC (mean ± std, 5 seeds)",
                   "f1": "Validation F1 @0.5 (mean ± std, 5 seeds)"}[metric])


# 1. optimizer curves -------------------------------------------------------------------
opt = p1["optimizer"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
cols = [BLUE, ORANGE, YELLOW, AQUA]
names = ["SGD", "SGD+Momentum", "RMSprop", "Adam"]
for it, c, n in zip(opt, cols, names):
    h = it["history_seed42"]
    ep = list(range(1, len(h["val_loss"]) + 1))
    axes[0].plot(ep, h["val_loss"], color=c, label=n)
    axes[1].plot(ep, h["val_pr_auc"], color=c, label=n)
axes[0].set_title("Validation loss (lower is better)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Binary cross-entropy"); axes[0].set_ylim(0.04, 0.2)
axes[1].set_title("Validation PR-AUC (higher is better)")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].set_ylim(0, 1)
axes[1].legend(loc="lower right")
axes[0].legend(loc="upper right")
fig.suptitle("Optimizer comparison - same MLP 32-16, seed 42, batch 64, 100 epochs",
             x=0.01, ha="left", fontsize=10, color=INK2)
save(fig, "fig1_optimizer_curves.png")

fig, ax = plt.subplots(figsize=(6.2, 2.6))
hbar(ax, opt, labels=["SGD lr 0.01", "SGD+Momentum lr 0.01", "RMSprop lr 0.001", "Adam lr 0.001"],
     best=1, title="Optimizers (5 seeds)")
save(fig, "fig1b_optimizer_bars.png")

# 2. learning rate & scheduler -----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
hbar(axes[0], p1["learning_rate"], title="Adam learning rate (constant)",
     labels=["lr 0.0001", "lr 0.0003", "lr 0.001 (baseline)", "lr 0.003", "lr 0.01"])
hbar(axes[1], p1["scheduler"], title="LR schedule (start lr 0.003)", best=0,
     labels=["Constant", "StepLR x0.3 / 30 ep", "Cosine annealing", "ReduceLROnPlateau"])
fig.tight_layout()
save(fig, "fig2_learning_rate.png")

# 3. batch size & regularization ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
hbar(axes[0], p1["batch_size"], title="Batch size (Adam lr 0.001, 100 epochs)",
     labels=["16", "32", "64 (baseline)", "128", "256"])
hbar(axes[1], p1["regularization"], title="Regularization",
     labels=["None (baseline)", "Dropout 0.2", "L2 1e-4", "Batch Norm", "Early Stop (p=20)", "Dropout+L2+ES"])
fig.tight_layout()
save(fig, "fig3_batch_regularization.png")

# 4. architecture / features / class weight ---------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 2.7), gridspec_kw={"width_ratios": [1.1, 1, 1]})
hbar(axes[0], p1["architecture"], title="Hidden layers",
     labels=["32-16 (baseline)", "64-32", "128-64", "64-64-32"])
hbar(axes[1], p1["features"], title="Features", labels=["8 raw", "11 (+engineered)"])
hbar(axes[2], p1["class_weight"], title="Class weight", labels=["None", "Balanced (x28.5)"])
for a in axes:
    a.set_xlabel("Val PR-AUC (5 seeds)")
fig.tight_layout()
save(fig, "fig4_arch_features.png")

# 5. phase 2 combined --------------------------------------------------------------------
items = p2["combined"]
fig, ax = plt.subplots(figsize=(8, 4.2))
hbar(ax, items, title="Combining the winners (11 inputs)",
     labels=[it["label"] for it in items], xlim=(0.6, 0.86))
save(fig, "fig5_combined.png")

# 6. overfitting: train vs val loss -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for ax, key, title in [(axes[0], "baseline", "Baseline 32-16, Adam 1e-3 (no early stopping)"),
                       (axes[1], "final", "Final 128-128 (T027), 15 inputs + Early Stopping")]:
    h = fin["history"][key]
    ep = list(range(1, len(h["train_loss"]) + 1))
    ax.plot(ep, h["train_loss"], color=BLUE, label="Train loss")
    ax.plot(ep, h["val_loss"], color=ORANGE, label="Validation loss")
    best = min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i])
    ax.scatter([best + 1], [h["val_loss"][best]], s=40, color=INK, zorder=5,
               edgecolor=SURFACE, linewidth=2)
    ax.text(0.98, 0.95, f"● best val loss {h['val_loss'][best]:.4f} at epoch {best + 1}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylim(0.0, 0.2)
axes[0].set_ylabel("BCE loss"); axes[0].legend(loc="center right")
fig.tight_layout()
save(fig, "fig6_train_val_loss.png")

# 7. threshold selection on out-of-fold predictions ----------------------------------------
oof = json.loads((RES / "threshold_oof.json").read_text())
sw = oof["sweep"]
t = [r["threshold"] for r in sw]
t_star = oof["by_cost_ratio"]["10"]["threshold"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(t, [r["cost"] for r in sw], color=BLUE)
c_star = next(r["cost"] for r in sw if r["threshold"] == t_star)
c_05 = next(r["cost"] for r in sw if r["threshold"] == 0.5)
axes[0].scatter([t_star, 0.5], [c_star, c_05], s=45, color=[ORANGE, INK2], zorder=5,
                edgecolor=SURFACE, linewidth=2)
axes[0].set_ylim(min(c_star, c_05) * 0.4, None)
axes[0].annotate(f"chosen t = {t_star}\ncost {c_star:.0f}", (t_star, c_star), xytext=(10, -34),
                 textcoords="offset points", fontsize=9, color=INK)
axes[0].annotate(f"default 0.5\ncost {c_05:.0f}", (0.5, c_05), xytext=(10, -26),
                 textcoords="offset points", fontsize=9, color=INK2)
axes[0].set_title("Cost per 5-Fold pass (miss = 10, false = 1)")
axes[0].set_xlabel("Alert threshold"); axes[0].set_ylabel("Total cost (units)")
axes[1].plot(t, [r["recall"] for r in sw], color=BLUE, label="Recall")
axes[1].plot(t, [r["precision"] for r in sw], color=ORANGE, label="Precision")
axes[1].plot(t, [r["f1"] for r in sw], color=AQUA, label="F1")
axes[1].axvline(t_star, color=INK2, linewidth=1, linestyle="--")
axes[1].set_title("Recall / Precision / F1 vs threshold (out-of-fold)")
axes[1].set_xlabel("Alert threshold"); axes[1].set_ylim(0, 1.02); axes[1].legend(loc="lower left")
fig.tight_layout()
save(fig, "fig7_threshold.png")

# 8. test-set business cost ---------------------------------------------------------------
test = fin["test"]
keys = ["never", "baseline", "mlp11", "final_default", "final"]
labels = ["Never alarm", "Baseline\n(t = 0.5)", f"First MLP\n(t = {test['mlp11']['threshold']})", "Final model\n(t = 0.5)",
          f"Final model\n(t = {t_star})"]
costs = [test[k]["cost"] for k in keys]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
colors = [MUTED] * 4 + [BLUE]
ax.bar(range(5), costs, color=colors, width=0.6)
for i, k in enumerate(keys):
    m = test[k]
    ax.text(i, costs[i] + 8, f"{costs[i]:.0f}", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(i, costs[i] / 2, f"miss {m['fn']}\nfalse {m['fp']}", ha="center", va="center",
            fontsize=8.5, color="white" if colors[i] == BLUE else INK)
ax.set_xticks(range(5), labels)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Total cost (units)")
ax.set_ylim(0, max(costs) * 1.12)
ax.set_title("Test set cost: 10 x missed + 1 x false alarm (51 failures)")
save(fig, "fig8_test_cost.png")

# 9. PR curve on test ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.8))
for key, c, n in [("baseline", MUTED, "Baseline"), ("mlp11", AQUA, "First MLP"), ("final", BLUE, "Final")]:
    d = fin["pr_curve"][key]
    ax.plot(d["recall"], d["precision"], color=c, label=f"{n} (AP {d['ap']:.3f})")
ax.axhline(51 / 1500, color=INK2, linewidth=1, linestyle=":", label="No-skill (0.034)")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_title("Precision-Recall curve (test)")
ax.legend(loc="lower left")
save(fig, "fig9_pr_curve.png")

# ---------------------------------------------------------------- fig 10: ROC curves
roc = json.loads((RES / "roc.json").read_text())
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for key, name, color in (("baseline", "Baseline", MUTED), ("final", "Final model", BLUE)):
    d = roc[key]
    ax.plot(d["fpr"], d["tpr"], color=color, label=f"{name} (AUC {d['roc_auc']:.3f})")
    ax.plot(1 - d["specificity"], d["recall"], "o", color=color, markersize=8, markeredgecolor=SURFACE)
    ax.annotate(f"threshold {d['threshold']:g}", (1 - d["specificity"], d["recall"]), xytext=(10, -12),
                textcoords="offset points", fontsize=9, color=INK2)
ax.plot([0, 1], [0, 1], "--", color=GRID, linewidth=1.2)
ax.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="Recall (true positive rate)")
ax.legend(loc="lower right")
save(fig, "fig10_roc_curve.png")

# ---------------------------------------------------------------- fig 11: SHAP
shap_res = json.loads((RES / "shap.json").read_text())
types = list(shap_res["by_failure_type"])
fig, axes = plt.subplots(1, 1 + len(types), figsize=(16, 3.8), gridspec_kw={"width_ratios": [1.3] + [1] * len(types)})
top = shap_res["mean_abs_shap"][::-1]
axes[0].barh([r["feature"] for r in top], [r["value"] for r in top], color=BLUE, height=0.65)
axes[0].set(title="All 1,500 test machines", xlabel="mean |SHAP| (log-odds)")
for ax, code in zip(axes[1:], types):
    d = shap_res["by_failure_type"][code]
    rows = d["mean_shap"][:5][::-1]
    ax.barh([r["feature"] for r in rows], [r["value"] for r in rows], height=0.6,
            color=[ORANGE if r["value"] > 0 else MUTED for r in rows])
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set(title=f"{code} failures ({d['machines']})", xlabel="mean SHAP (log-odds)")
for ax in axes:
    ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig11_shap.png")

# ---------------------------------------------------------------- fig 12: random search
rs = json.loads((RES / "random_search.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3.4))
means = [r["pr_auc"]["mean"] for r in rs["samples"]]
ax.errorbar(range(1, len(means) + 1), means, yerr=[r["pr_auc"]["std"] for r in rs["samples"]], fmt="o", color=MUTED,
            ecolor=GRID, markersize=5, label=f"{len(means)} random configs")
ax.axhline(rs["final"]["pr_auc"]["mean"], color=BLUE, label=f"MLP 64-32 ({rs['final']['pr_auc']['mean']:.3f})")
ax.set(title="Random Search (validation, 5 seeds)", xlabel="Config, best to worst", ylabel="PR-AUC (mean ± std)")
ax.legend(loc="lower left")
save(fig, "fig12_random_search.png")

# ---------------------------------------------------------------- fig 13: from 11 to 15 inputs
steps = json.loads((ROOT / "models" / "analysis.json").read_text(encoding="utf-8"))["features"]["steps"]
names = ["MLP 64-32\n11 inputs", "+ strain_ratio\n(12 inputs)", "+ all 4 rule inputs\n(15 inputs)",
         "Re-tuned 128-128\n(final, T027)"]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
missed, false = [r["fn"] * 10 for r in steps], [r["fp"] for r in steps]
ax.bar(range(len(steps)), missed, color=BLUE, width=0.6, label="10 x missed")
ax.bar(range(len(steps)), false, bottom=missed, color=ORANGE, width=0.6, label="1 x false alarm", edgecolor=SURFACE, linewidth=2)
for i, r in enumerate(steps):
    ax.text(i, r["cost"] + 10, f"{r['cost']:.0f}", ha="center", fontsize=11, fontweight="bold", color=INK)
ax.set_xticks(range(len(steps)), names)
ax.set_ylim(0, steps[0]["cost"] * 1.3)
ax.grid(axis="x", visible=False)
ax.set(ylabel="Cost per pass (8,500 machines)", title="Cross-validation cost: 10 repeats of 5-Fold, single model")
ax.legend(loc="upper right", ncol=2)
save(fig, "fig13_rule_features.png")
