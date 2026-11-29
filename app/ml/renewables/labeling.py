"""
Deterministic Renewables inverter maintenance labels from telemetry evidence (U2.13.3).

Labels are derived from observable metric bands and short-horizon trends —
aligned with U2.4 Renewables rule-based condition thresholds
(``app.utilities.renewables.health``).

Positive class (maintenance_label=1): cumulative operational-risk score >=
``PDM_LABEL_SCORE_THRESHOLD`` (default 5 — Buildings parity).
Negative class (maintenance_label=0): score < threshold.

POC ASSUMPTION — NOT CERTIFIED RUL / PLANT ENGINEERING STANDARD.
Simulator-derived supervision: validation metrics are optimistic.

NOT used as label inputs:
- AQI / weather fields
- simulator scenario name / zone behavior enum
- zone_id identity alone
- stored profile condition string
- ML predictions
- SOL/WT-only resource metrics as primary labels
"""

from __future__ import annotations

import pandas as pd

from app.ml.renewables.constants import LABEL_STRATEGY, PDM_LABEL_SCORE_THRESHOLD
from app.utilities.renewables import health as renewables_health

LABEL_COLUMN = "maintenance_label"
LABEL_SCORE_COLUMN = "maintenance_label_score"


def add_renewables_labels(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic binary target and rule score."""
    if features is None or features.empty:
        out = features.copy() if features is not None else pd.DataFrame()
        out[LABEL_SCORE_COLUMN] = pd.Series(dtype="int64")
        out[LABEL_COLUMN] = pd.Series(dtype="int64")
        return out

    out = features.copy()
    score = pd.Series(0, index=out.index, dtype="int64")

    online = _numeric(out, "inverter_online")
    shortfall = _numeric(out, "power_shortfall_frac")
    power_slope = _numeric(out, "active_power_slope")
    eff_drop = _numeric(out, "efficiency_drop_pp")
    eff_slope = _numeric(out, "efficiency_slope")

    # Discrete offline — cite renewables_health.INVERTER_OFFLINE
    offline = online.lt(renewables_health.INVERTER_OFFLINE).fillna(False)
    score += offline.astype(int) * 5

    # Power shortfall — cite renewables_health.POWER_SHORTFALL_*
    score += shortfall.ge(renewables_health.POWER_SHORTFALL_CRITICAL).fillna(
        False
    ).astype(int) * 4
    score += shortfall.ge(renewables_health.POWER_SHORTFALL_HIGH).fillna(False).astype(
        int
    ) * 3
    score += shortfall.ge(renewables_health.POWER_SHORTFALL_WARN).fillna(False).astype(
        int
    ) * 2
    score += (
        shortfall.ge(renewables_health.POWER_SHORTFALL_WARN).fillna(False)
        & power_slope.le(renewables_health.POWER_FALL_SLOPE).fillna(False)
        & ~offline
    ).astype(int) * 2

    # Efficiency drop — cite renewables_health.EFF_DROP_*
    score += eff_drop.ge(renewables_health.EFF_DROP_CRITICAL).fillna(False).astype(
        int
    ) * 4
    score += eff_drop.ge(renewables_health.EFF_DROP_HIGH).fillna(False).astype(int) * 3
    score += eff_drop.ge(renewables_health.EFF_DROP_WARN).fillna(False).astype(int) * 2
    score += (
        eff_drop.ge(renewables_health.EFF_DROP_WARN).fillna(False)
        & eff_slope.le(renewables_health.EFF_FALL_SLOPE).fillna(False)
        & ~offline
    ).astype(int) * 2

    # Combined power + efficiency stress
    score += (
        shortfall.ge(renewables_health.POWER_SHORTFALL_WARN).fillna(False)
        & eff_drop.ge(renewables_health.EFF_DROP_WARN).fillna(False)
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
    "add_renewables_labels",
    "label_distribution",
    "label_strategy_name",
]
