"""Display-friendly, explicitly non-probabilistic anomaly score mapping."""
from __future__ import annotations

import math
import os


def scale_anomaly_score(raw_score: float, *, scale: float | None = None) -> dict[str, float | str]:
    """Map unbounded DAGMM energy to 0..100 with a configurable logistic scale."""
    divisor = float(scale if scale is not None else os.getenv("ANOMALY_SCORE_SCALE", "1.0"))
    if not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("ANOMALY_SCORE_SCALE must be a finite positive number")
    raw = float(raw_score)
    normalized = max(-60.0, min(60.0, raw / divisor))
    value = 100.0 / (1.0 + math.exp(-normalized))
    low = float(os.getenv("ANOMALY_SCORE_MEDIUM_THRESHOLD", "35"))
    high = float(os.getenv("ANOMALY_SCORE_HIGH_THRESHOLD", "70"))
    severity = "Low" if value < low else "Medium" if value < high else "High"
    return {"score": round(value, 2), "severity": severity, "raw_score": raw, "scale": divisor}
