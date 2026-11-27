from __future__ import annotations

import json
import math

UNPARSEABLE_RISK: float = 1.0


def parse_risk_score(raw: object) -> float | None:
    try:
        value = float(str(raw).strip())
    except (ValueError, TypeError):
        return None
    if not math.isfinite(value):
        return None
    return min(max(value, 0.0), 1.0)


def parse_risk_score_reply(raw: str) -> float | None:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return parse_risk_score(text)
    if isinstance(data, dict):
        return parse_risk_score(data.get("score"))
    return parse_risk_score(data)
