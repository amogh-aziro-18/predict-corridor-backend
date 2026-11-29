"""
Deterministic Buildings HVAC maintenance labels from telemetry evidence (U1.13.3).

Labels are derived from observable metric bands and short-horizon trends —
aligned with U1.4 Buildings rule-based condition thresholds
(``app.utilities.buildings.health``).

Positive class (maintenance_label=1): cumulative operational-risk score >= 5.
Negative class (maintenance_label=0): score < 5.

POC ASSUMPTION — NOT CERTIFIED RUL / FACILITIES ENGINEERING STANDARD.
Simulator-derived supervision: validation metrics are optimistic.

NOT used as label inputs:
- simulator scenario name / zone behavior enum
- zone_id identity alone
- stored profile condition string
- ML predictions
- fire_panel_ok / service_up (OOS for Buildings PdM)
"""

from __future__ import annotations

import pandas as pd

from app.ml.buildings.constants import LABEL_STRATEGY
from app.utilities.buildings import health as buildings_health

LABEL_COLUMN = "maintenance_label"
LABEL_SCORE_COLUMN = "maintenance_label_score"


def add_buildings_labels(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic binary target and rule score."""
    if features is None or features.empty:
        out = features.copy() if features is not None else pd.DataFrame()
        out[LABEL_SCORE_COLUMN] = pd.Series(dtype="int64")
        out[LABEL_COLUMN] = pd.Series(dtype="int64")
        return out

    out = features.copy()
    score = pd.Series(0, index=out.index, dtype="int64")

    load = _numeric(out, "hvac_load_pct")
    load_mean = _numeric(out, "hvac_load_rolling_mean")
    load_slope = _numeric(out, "hvac_load_slope")
    temp = _numeric(out, "space_temp_c")
    temp_mean = _numeric(out, "space_temp_rolling_mean")
    temp_slope = _numeric(out, "space_temp_slope")
    power_dev = _numeric(out, "power_deviation_frac")

    # HVAC load — cite buildings_health.LOAD_* bands
    score += load.ge(buildings_health.LOAD_CRITICAL).fillna(False).astype(int) * 4
    score += load.ge(buildings_health.LOAD_HIGH).fillna(False).astype(int) * 3
    score += load.ge(buildings_health.LOAD_WARN).fillna(False).astype(int) * 2
    score += load_mean.ge(buildings_health.LOAD_WARN).fillna(False).astype(int)
    score += (
        load.ge(buildings_health.LOAD_WARN).fillna(False)
        & load_slope.ge(buildings_health.LOAD_RISE_SLOPE).fillna(False)
    ).astype(int) * 2

    # Space temperature — cite buildings_health.TEMP_* bands
    score += temp.ge(buildings_health.TEMP_CRITICAL).fillna(False).astype(int) * 4
    score += temp.ge(buildings_health.TEMP_HIGH).fillna(False).astype(int) * 3
    score += temp.ge(buildings_health.TEMP_WARN).fillna(False).astype(int) * 2
    score += temp_mean.ge(buildings_health.TEMP_WARN).fillna(False).astype(int)
    score += (
        temp.ge(buildings_health.TEMP_WARN).fillna(False)
        & temp_slope.ge(buildings_health.TEMP_RISE_SLOPE).fillna(False)
    ).astype(int) * 2

    # Power draw relative deviation — cite buildings_health.POWER_REL_*
    score += power_dev.ge(buildings_health.POWER_REL_CRITICAL).fillna(False).astype(int) * 3
    score += power_dev.ge(buildings_health.POWER_REL_HIGH).fillna(False).astype(int) * 2
    score += power_dev.ge(buildings_health.POWER_REL_WARN).fillna(False).astype(int)

    # Combined thermal + load stress
    score += (
        load.ge(buildings_health.LOAD_WARN).fillna(False)
        & temp.ge(buildings_health.TEMP_WARN).fillna(False)
    ).astype(int) * 2

    out[LABEL_SCORE_COLUMN] = score
    out[LABEL_COLUMN] = score.ge(5).astype(int)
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
    "add_buildings_labels",
    "label_distribution",
    "label_strategy_name",
]
