"""
Deterministic Airport fuel-farm maintenance labels from telemetry evidence (U3.13.3).

Labels are derived from observable metric bands and short-horizon trends —
aligned with U3.4 Airport rule-based condition thresholds
(``app.utilities.airport.health``):

- ``DISCRETE_OFFLINE`` — fuel_system_ok offline
- ``FUEL_SHORTFALL_WARN`` / ``FUEL_SHORTFALL_HIGH`` / ``FUEL_SHORTFALL_CRITICAL``
- ``FUEL_FALL_SLOPE``
- ``POWER_REL_WARN`` / ``POWER_REL_HIGH`` / ``POWER_REL_CRITICAL``

Positive class (maintenance_label=1): cumulative operational-risk score >=
``PDM_LABEL_SCORE_THRESHOLD`` (default 5 — Buildings/Renewables parity).
Negative class (maintenance_label=0): score < threshold.

POC ASSUMPTION — NOT CERTIFIED RUL / FUEL-QA / AIRSIDE STANDARD.
Simulator-derived supervision: validation metrics are optimistic.

NOT used as label inputs:
- AQI / weather fields
- simulator scenario name / zone behavior enum
- zone_id identity alone
- stored profile condition string
- ML predictions
- RWY lighting_ok / APR pump_online as PdM entities
"""

from __future__ import annotations

import pandas as pd

from app.ml.airport.constants import LABEL_STRATEGY, PDM_LABEL_SCORE_THRESHOLD
from app.utilities.airport import health as airport_health

LABEL_COLUMN = "maintenance_label"
LABEL_SCORE_COLUMN = "maintenance_label_score"


def add_airport_labels(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic binary target and rule score."""
    if features is None or features.empty:
        out = features.copy() if features is not None else pd.DataFrame()
        out[LABEL_SCORE_COLUMN] = pd.Series(dtype="int64")
        out[LABEL_COLUMN] = pd.Series(dtype="int64")
        return out

    out = features.copy()
    score = pd.Series(0, index=out.index, dtype="int64")

    fuel_ok = _numeric(out, "fuel_system_ok")
    shortfall = _numeric(out, "fuel_shortfall_frac")
    fuel_slope = _numeric(out, "fuel_level_slope")
    power_dev = _numeric(out, "power_deviation_frac")

    # Discrete offline — cite airport_health.DISCRETE_OFFLINE
    offline = fuel_ok.lt(airport_health.DISCRETE_OFFLINE).fillna(False)
    score += offline.astype(int) * 5

    # Fuel shortfall — cite airport_health.FUEL_SHORTFALL_*
    score += shortfall.ge(airport_health.FUEL_SHORTFALL_CRITICAL).fillna(False).astype(
        int
    ) * 4
    score += shortfall.ge(airport_health.FUEL_SHORTFALL_HIGH).fillna(False).astype(
        int
    ) * 3
    score += shortfall.ge(airport_health.FUEL_SHORTFALL_WARN).fillna(False).astype(
        int
    ) * 2
    score += (
        shortfall.ge(airport_health.FUEL_SHORTFALL_WARN).fillna(False)
        & fuel_slope.le(airport_health.FUEL_FALL_SLOPE).fillna(False)
        & ~offline
    ).astype(int) * 2

    # Power relative deviation — cite airport_health.POWER_REL_*
    score += power_dev.ge(airport_health.POWER_REL_CRITICAL).fillna(False).astype(
        int
    ) * 4
    score += power_dev.ge(airport_health.POWER_REL_HIGH).fillna(False).astype(int) * 3
    score += power_dev.ge(airport_health.POWER_REL_WARN).fillna(False).astype(int) * 2

    # Combined fuel shortfall + power stress
    score += (
        shortfall.ge(airport_health.FUEL_SHORTFALL_WARN).fillna(False)
        & power_dev.ge(airport_health.POWER_REL_WARN).fillna(False)
        & ~offline
    ).astype(int) * 2

    out[LABEL_SCORE_COLUMN] = score
    out[LABEL_COLUMN] = score.ge(PDM_LABEL_SCORE_THRESHOLD).astype(int)
    return out


def label_distribution(features: pd.DataFrame) -> dict[str, int]:
    if LABEL_COLUMN not in features.columns:
        return {"normal": 0, "maintenance_risk": 0}
    counts = features[LABEL_COLUMN].value_counts().to_dict()
    return {
        "normal": int(counts.get(0, 0)),
        "maintenance_risk": int(counts.get(1, 0)),
    }


def label_strategy_name() -> str:
    return LABEL_STRATEGY


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(float("nan"), index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


__all__ = [
    "LABEL_COLUMN",
    "LABEL_SCORE_COLUMN",
    "add_airport_labels",
    "label_distribution",
    "label_strategy_name",
]
