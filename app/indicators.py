"""Indicator cards that tell the technician which physical quantity is abnormal."""
from __future__ import annotations

from src.rules import (HEAT_MIN_DIFF, HEAT_MIN_RPM, NEAR, OK, POWER_MAX, POWER_MIN, RISK, WATCH, WEAR_MAX, check,
                       measure)


def _heat_severity(diff: float, rpm: float, status: str) -> float:
    """Both conditions must hold for a heat failure, so severity uses the sum when at risk and the worse gap otherwise."""
    if status == RISK:
        return (HEAT_MIN_DIFF - diff) / HEAT_MIN_DIFF + (HEAT_MIN_RPM - rpm) / HEAT_MIN_RPM
    return -max(max(0.0, (diff - HEAT_MIN_DIFF) / HEAT_MIN_DIFF), max(0.0, (rpm - HEAT_MIN_RPM) / HEAT_MIN_RPM))


def _cards(row: dict) -> list[dict]:
    m = measure(row)
    status = check(m)
    diff, rpm, power, strain, limit, wear = (m[k] for k in ("temp_diff", "rpm", "power", "strain", "strain_limit", "wear"))
    return [
        {"key": "heat", "name": "การระบายความร้อน", "short": "ระบายความร้อน", "whatif": "process_temp",
         "value": diff, "display": f"{diff:.1f} K", "scale": [6, 13], "safe": [HEAT_MIN_DIFF, 13],
         "watch_band": [[HEAT_MIN_DIFF, HEAT_MIN_DIFF * (1 + NEAR)]],
         "status": status["heat"], "severity": _heat_severity(diff, rpm, status["heat"]),
         "note": f"อุณหภูมิกระบวนการ − อากาศ เสี่ยงเมื่อต่ำกว่า {HEAT_MIN_DIFF} K ร่วมกับรอบหมุนต่ำกว่า "
                 f"{HEAT_MIN_RPM:,} rpm (ตอนนี้ {rpm:,.0f} rpm)"},
        {"key": "power", "name": "กำลังเครื่อง (Power)", "short": "Power", "whatif": "torque",
         "value": power, "display": f"{power:,.0f} W", "scale": [0, 12000], "safe": [POWER_MIN, POWER_MAX],
         "watch_band": [[POWER_MIN, POWER_MIN * (1 + NEAR)], [POWER_MAX * (1 - NEAR), POWER_MAX]],
         "status": status["power"],
         "severity": max((POWER_MIN - power) / POWER_MIN, (power - POWER_MAX) / POWER_MAX),
         "note": f"แรงบิด × ความเร็วเชิงมุม ช่วงปลอดภัย {POWER_MIN:,}–{POWER_MAX:,} W"},
        {"key": "strain", "name": "แรงกระทำต่อเครื่องมือ (Strain)", "short": "Strain", "whatif": "tool_wear",
         "value": strain, "display": f"{strain:,.0f} min·Nm", "scale": [0, 16000], "safe": [0, limit],
         "watch_band": [[limit * (1 - NEAR), limit]],
         "status": status["strain"], "severity": (strain - limit) / limit,
         "note": f"การสึก × แรงบิด เกณฑ์ของสินค้าเกรด {row['Type']} ไม่เกิน {limit:,} min·Nm"},
        {"key": "wear", "name": "การสึกของเครื่องมือ", "short": "Tool wear", "whatif": "tool_wear",
         "value": wear, "display": f"{wear:.0f} นาที", "scale": [0, 255], "safe": [0, WEAR_MAX],
         "watch_band": [[WEAR_MAX * (1 - NEAR), WEAR_MAX]],
         "status": status["wear"], "severity": (wear - WEAR_MAX) / WEAR_MAX,
         "note": f"ตั้งแต่ {WEAR_MAX} นาทีขึ้นไปเข้าช่วงที่เครื่องมือมักแตกหัก"},
    ]


def indicators(row: dict) -> list[dict]:
    """Four cards; the most severe one among the worst status is marked as the main cause."""
    cards = _cards(row)
    for card in cards:
        card["risk"] = card["status"] == RISK
        card["main"] = False
    flagged = next((group for level in (RISK, WATCH) if (group := [c for c in cards if c["status"] == level])), [])
    if flagged:
        max(flagged, key=lambda c: c["severity"])["main"] = True
    return cards
