"""Physical failure rules of the AI4I 2020 machines.

The limits are used twice: src.data.rule_features turns them into 4 of the 15 model inputs, and check() explains WHY a
machine is at risk (web app, error analysis). check() itself never changes the predicted probability.
Limits come from the dataset description (S. Matzka, 2020).
"""
from __future__ import annotations

import math
from typing import Mapping

HEAT_MIN_DIFF = 8.6                                    # K, process - air temperature
HEAT_MIN_RPM = 1380                                    # rpm
POWER_MIN, POWER_MAX = 3500, 9000                      # W
STRAIN_MAX = {"L": 11000, "M": 12000, "H": 13000}      # min*Nm, by product grade
WEAR_MAX = 200                                         # min
NEAR = 0.1                                             # "watch" = within 10% of a limit

OK, WATCH, RISK = "ok", "watch", "risk"


def measure(row: Mapping) -> dict:
    """Physical quantities of one machine (raw AI4I column names)."""
    rpm, torque, wear = row["Rotational speed [rpm]"], row["Torque [Nm]"], row["Tool wear [min]"]
    return {
        "temp_diff": row["Process temperature [K]"] - row["Air temperature [K]"],
        "rpm": rpm,
        "power": torque * rpm * 2 * math.pi / 60,
        "strain": wear * torque,
        "strain_limit": STRAIN_MAX[row["Type"]],
        "wear": wear,
    }


def _level(risk: bool, watch: bool) -> str:
    return RISK if risk else WATCH if watch else OK


def check(m: Mapping) -> dict[str, str]:
    """Status of the four failure mechanisms for the output of measure()."""
    diff, rpm, power, strain, limit, wear = (m[k] for k in ("temp_diff", "rpm", "power", "strain", "strain_limit", "wear"))
    return {
        "heat": _level(diff < HEAT_MIN_DIFF and rpm < HEAT_MIN_RPM,
                       diff < HEAT_MIN_DIFF * (1 + NEAR) and rpm < HEAT_MIN_RPM * (1 + NEAR)),
        "power": _level(power < POWER_MIN or power > POWER_MAX,
                        power < POWER_MIN * (1 + NEAR) or power > POWER_MAX * (1 - NEAR)),
        "strain": _level(strain > limit, strain > limit * (1 - NEAR)),
        "wear": _level(wear >= WEAR_MAX, wear >= WEAR_MAX * (1 - NEAR)),
    }
