"""Extension: predict how many cycles a jet engine has left (NASA C-MAPSS FD001) and test whether history helps.

    python extension_lstm/train_rul.py

Three models see the same engines and the same moments:
  mlp_latest   MLP on the newest sensor readings only (a snapshot, like the main project)
  mlp_window   MLP on the last 30 cycles flattened into one row
  lstm_window  LSTM on the last 30 cycles in order
Each gets 12 settings, chosen on validation engines over 3 engine splits. The winner of each is then trained with
5 new seeds and scored once on the 100 test engines. Writes extension_lstm/results/rul.json.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # needed for repeatable LSTM runs on the GPU

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLS = ["engine", "cycle", "set1", "set2", "set3", *(f"s{i}" for i in range(1, 22))]
WINDOW, RUL_CAP, ALERT = 30, 125, 30  # cycles
SEARCH_SEEDS, FINAL_SEEDS, VAL_ENGINES = (0, 1, 2), (10, 11, 12, 13, 14), 20
BATCH, MAX_EPOCHS, PATIENCE = 256, 150, 15

LRS, DROPOUTS = (1e-3, 3e-3), (0.0, 0.2)
MLP_GRID = [{"hidden": h, "dropout": d, "lr": lr}
            for h, d, lr in itertools.product([(64, 32), (128, 64), (128, 128)], DROPOUTS, LRS)]
LSTM_GRID = [{"hidden": h, "layers": n, "dropout": 0.2, "lr": lr}
             for h, n, lr in itertools.product([32, 64, 128], [1, 2], LRS)]
GRIDS = {"mlp_latest": MLP_GRID, "mlp_window": MLP_GRID, "lstm_window": LSTM_GRID}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(HERE / "data" / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLS)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple, dropout: float):
        super().__init__()
        layers = [nn.Flatten()]
        for h in hidden:
            layers += [nn.Linear(n_in, h), nn.ReLU(), nn.Dropout(dropout)]
            n_in = h
        self.net = nn.Sequential(*layers, nn.Linear(n_in, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class LSTM(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(1)


def build(kind: str, cfg: dict, n_features: int) -> nn.Module:
    if kind == "lstm_window":
        return LSTM(n_features, cfg["hidden"], cfg["layers"], cfg["dropout"])
    return MLP(n_features * (1 if kind == "mlp_latest" else WINDOW), cfg["hidden"], cfg["dropout"])


def windows(df: pd.DataFrame, features: list[str], mean, std) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every full 30-cycle window, the cycles left at its end, and its engine."""
    X, rul, engine = [], [], []
    for eng, g in df.groupby("engine"):
        v = ((g[features].to_numpy() - mean) / std).astype(np.float32)
        for end in range(WINDOW, len(v) + 1):
            X.append(v[end - WINDOW:end])
            rul.append(len(v) - end)
            engine.append(eng)
    return np.stack(X), np.array(rul, dtype=np.float32), np.array(engine)


def prepare(train: pd.DataFrame, seed: int) -> dict:
    """Split by engine (never by row) and fit the scaler on the training engines only."""
    engines = train["engine"].unique()
    val = np.random.default_rng(seed).choice(engines, VAL_ENGINES, replace=False)
    fit, held = train[~train["engine"].isin(val)], train[train["engine"].isin(val)]
    features = [c for c in COLS[2:] if fit[c].nunique() > 2]  # constant columns carry no information
    mean, std = fit[features].mean().to_numpy(), fit[features].std().to_numpy()
    Xt, yt, _ = windows(fit, features, mean, std)
    Xv, yv, _ = windows(held, features, mean, std)
    to = lambda a: torch.tensor(a, device=DEVICE)  # noqa: E731
    return {"X": to(Xt), "y": to(np.minimum(yt, RUL_CAP)), "Xv": to(Xv), "yv": to(np.minimum(yv, RUL_CAP)),
            "features": features, "mean": mean, "std": std}


def view(kind: str, X: torch.Tensor) -> torch.Tensor:
    return X[:, -1:] if kind == "mlp_latest" else X


def fit_model(kind: str, cfg: dict, d: dict, seed: int) -> tuple[nn.Module, float, int, float]:
    torch.manual_seed(seed)
    model = build(kind, cfg, len(d["features"])).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    X, Xv, y = view(kind, d["X"]), view(kind, d["Xv"]), d["y"] / RUL_CAP
    best, best_state, best_epoch, t0 = np.inf, None, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(X), device=DEVICE).split(BATCH):
            opt.zero_grad()
            nn.functional.mse_loss(model(X[idx]), y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rmse = float(torch.sqrt(((predict(model, Xv) - d["yv"]) ** 2).mean()))
        if rmse < best:
            best, best_epoch = rmse, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best, best_epoch, time.time() - t0


def predict(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b) for b in X.split(8192)]) * RUL_CAP


def test_scores(pred: np.ndarray, true: np.ndarray) -> dict:
    err = pred - true
    due, alarm = true <= ALERT, pred <= ALERT
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "rmse_capped": float(np.sqrt(((pred - np.minimum(true, RUL_CAP)) ** 2).mean())),
            "nasa_score": float(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1).sum()),
            "due_engines": int(due.sum()), "caught": int((due & alarm).sum()), "missed": int((due & ~alarm).sum()),
            "false_alarms": int((~due & alarm).sum())}


def main():
    torch.use_deterministic_algorithms(True)
    train, test = read("train"), read("test")
    true = pd.read_csv(HERE / "data" / "RUL_FD001.txt", header=None)[0].to_numpy(dtype=float)
    assert test.groupby("engine").size().min() >= WINDOW

    splits = {s: prepare(train, s) for s in (*SEARCH_SEEDS, *FINAL_SEEDS)}
    out = {"dataset": "C-MAPSS FD001", "window": WINDOW, "rul_cap": RUL_CAP, "alert_cycles": ALERT,
           "validation_engines": VAL_ENGINES, "search_seeds": SEARCH_SEEDS, "final_seeds": FINAL_SEEDS,
           "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "torch": torch.__version__,
           "features": splits[SEARCH_SEEDS[0]]["features"], "true_rul": true.tolist(), "models": {}}
    for kind, grid in GRIDS.items():
        search = []
        for cfg in grid:
            val = [fit_model(kind, cfg, splits[s], s)[1] for s in SEARCH_SEEDS]
            search.append({"config": cfg, "val_rmse": float(np.mean(val)), "val_rmse_runs": val})
        search.sort(key=lambda r: r["val_rmse"])
        cfg = search[0]["config"]
        runs, preds = [], []
        for s in FINAL_SEEDS:
            d = splits[s]
            model, val, epoch, seconds = fit_model(kind, cfg, d, s)
            last = np.stack([((g[d["features"]].to_numpy()[-WINDOW:] - d["mean"]) / d["std"]).astype(np.float32)
                             for _, g in test.groupby("engine")])
            pred = predict(model, view(kind, torch.tensor(last, device=DEVICE))).cpu().numpy()
            runs.append({"seed": s, "val_rmse": val, "best_epoch": epoch, "seconds": seconds, **test_scores(pred, true)})
            preds.append(pred.tolist())
        keys = [k for k in runs[0] if k not in ("seed", "due_engines")]
        out["models"][kind] = {
            "config": cfg, "parameters": sum(p.numel() for p in model.parameters()), "search": search, "runs": runs,
            "summary": {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                        for k in keys}, "test_predictions": preds}
        print(kind, cfg, {k: f"{v['mean']:.2f}±{v['std']:.2f}" for k, v in out["models"][kind]["summary"].items()}, flush=True)
    (HERE / "results" / "rul.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
