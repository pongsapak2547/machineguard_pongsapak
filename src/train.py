"""Training loop, metrics and helpers shared by experiments and final training."""
from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

from .data import Splits
from .model import MLP, count_params


@dataclass
class Config:
    hidden: tuple[int, ...] = (32, 16)
    dropout: float = 0.0
    batch_norm: bool = False
    optimizer: str = "adam"          # sgd | sgd_momentum | adam | adamw | rmsprop
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.0        # L2 regularization
    scheduler: str = "none"          # none | step | cosine | plateau
    batch_size: int = 64
    epochs: int = 100
    early_stopping: int = 0          # patience in epochs (0 = off)
    class_weight: bool = False       # weight failure class by n/(2*n_pos)
    engineered: bool = False         # add physics features
    rules: bool = False              # add inputs built from the documented failure limits
    seed: int = 42
    label: str = ""

    def to_dict(self):
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(cfg: Config, params):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd_momentum":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def make_scheduler(cfg: Config, opt):
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.3)
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    raise ValueError(cfg.scheduler)


def metrics_at(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def _bce(logits, y, w_pos: float, w_neg: float):
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if w_pos != 1.0 or w_neg != 1.0:
        loss = loss * torch.where(y > 0.5, w_pos, w_neg)
    return loss.mean()


def train_model(cfg: Config, splits: Splits, verbose: bool = False):
    """Train one model. Returns (model, history, val_metrics@0.5, val_proba)."""
    set_seed(cfg.seed)
    Xtr = torch.from_numpy(splits.X_train)
    ytr = torch.from_numpy(splits.y_train)
    Xva = torch.from_numpy(splits.X_val)
    yva = torch.from_numpy(splits.y_val)

    model = MLP(Xtr.shape[1], cfg.hidden, cfg.dropout, cfg.batch_norm)
    opt = make_optimizer(cfg, model.parameters())
    sched = make_scheduler(cfg, opt)

    if cfg.class_weight:  # sklearn "balanced": n / (2 * n_class)
        n, n_pos = len(ytr), float(ytr.sum())
        w_pos, w_neg = n / (2 * n_pos), n / (2 * (n - n_pos))
    else:
        w_pos = w_neg = 1.0

    g = torch.Generator().manual_seed(cfg.seed)
    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": []}
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot = 0.0
        for i in range(0, len(Xtr), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            if cfg.batch_norm and len(idx) < 2:
                continue
            opt.zero_grad()
            loss = _bce(model(Xtr[idx]), ytr[idx], w_pos, w_neg)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        train_loss = tot / len(Xtr)

        model.eval()
        with torch.no_grad():
            # validation loss is always the unweighted BCE so runs are comparable
            v_logits = model(Xva)
            val_loss = nn.functional.binary_cross_entropy_with_logits(v_logits, yva).item()
            v_proba = torch.sigmoid(v_logits).numpy()
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["val_pr_auc"].append(float(average_precision_score(splits.y_val, v_proba)))
        hist["lr"].append(opt.param_groups[0]["lr"])

        if sched is not None:
            sched.step(val_loss) if cfg.scheduler == "plateau" else sched.step()

        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if cfg.early_stopping and bad >= cfg.early_stopping:
            if verbose:
                print(f"early stop at epoch {epoch} (best {best_epoch})")
            break
        if verbose and epoch % 10 == 0:
            print(f"ep {epoch:3d} train {train_loss:.4f} val {val_loss:.4f} pr-auc {hist['val_pr_auc'][-1]:.3f}")

    if cfg.early_stopping and best_state is not None:
        model.load_state_dict(best_state)  # restore best weights

    val_proba = model.predict_proba(Xva).numpy()
    m = metrics_at(splits.y_val, val_proba, 0.5)
    m.update(
        best_val_loss=float(best_loss),
        best_epoch=int(best_epoch),
        epochs_run=len(hist["val_loss"]),
        final_train_loss=hist["train_loss"][-1],
        final_val_loss=hist["val_loss"][-1],
        params=count_params(model),
    )
    return model, hist, m, val_proba
