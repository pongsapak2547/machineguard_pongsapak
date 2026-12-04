"""Exact Shapley values of a model's log-odds against a set of background machines.

Columns that describe one thing (the one-hot grade columns) are switched together as one input. Every combination of
inputs is covered, so there is no sampling error; the values explain the model, they do not prove what breaks a machine.
"""
from __future__ import annotations

from math import factorial

import numpy as np
import torch

from .data import TYPE_COLS

CHUNK = 512  # combinations per forward pass


def input_groups(features: list[str]) -> dict[str, list[int]]:
    """Input name -> column numbers; the grade columns become one input called Type."""
    groups = {f: [i] for i, f in enumerate(features) if f not in TYPE_COLS}
    return {**groups, "Type": [i for i, f in enumerate(features) if f in TYPE_COLS]}


class ExactShapley:
    def __init__(self, model, background: np.ndarray, groups: dict[str, list[int]]):
        n = len(groups)
        self.model, self.background, self.names, self.groups = model, background, list(groups), list(groups.values())
        self.combos = np.arange(2 ** n)  # bit k is set when input k is known
        known = (self.combos[:, None] >> np.arange(n) & 1).astype(bool)
        size = known.sum(axis=1)
        join = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)] + [0.0])
        self.weights = np.where(known, join[size - 1][:, None], -join[size][:, None]).T  # Shapley formula as a matrix

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> dict:
        """Base value, log-odds and contribution of every input for one scaled machine."""
        # An input that already equals the background machine changes nothing, so only the differing ones are switched.
        differs = np.stack([(self.background[:, cols] != x[cols]).any(axis=1) for cols in self.groups], axis=1)
        bits = differs @ (1 << np.arange(len(self.groups)))
        total = np.zeros(len(self.combos))
        for mask in np.unique(bits):
            combos, where = np.unique(self.combos & mask, return_inverse=True)
            columns = np.zeros((len(combos), len(x)), dtype=bool)
            for k, cols in enumerate(self.groups):
                columns[:, cols] = (combos >> k & 1).astype(bool)[:, None]
            rows, row = torch.from_numpy(self.background[bits == mask]), torch.from_numpy(x)
            value = [self.model(torch.where(part[:, None, :], row, rows).reshape(-1, len(x)))
                     .reshape(len(part), -1).double().sum(dim=1)
                     for part in torch.from_numpy(columns).split(CHUNK)]
            total += torch.cat(value).numpy()[where]
        value = total / len(self.background)
        return {"base": float(value[0]), "log_odds": float(value[-1]), "shap": self.weights @ value}
