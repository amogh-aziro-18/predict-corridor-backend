"""
Deterministic Rail signalling-cabin maintenance labels from telemetry evidence (U4.13.3).

Labels are derived from observable metric bands aligned with U4.4 Rail
rule-based condition thresholds (``app.utilities.rail.health``). Only these
constants are cited:

- ``DISCRETE_OFFLINE`` — signal_ok / interlocking_ok offline (< threshold)
- ``POWER_REL_WARN`` / ``POWER_REL_HIGH`` / ``POWER_REL_CRITICAL``

Positive class (maintenance_label=1): cumulative operational-risk score >=
``PDM_LABEL_SCORE_THRESHOLD`` (default 5 — Buildings/Airport parity).
Negative class (maintenance_label=0): score < threshold.

POC ASSUMPTION — NOT CERTIFIED RUL / RAMS / CENELEC / EN 50126 STANDARD.
Simulator-derived supervision: validation metrics are optimistic.

NOT used as label inputs:
- AQI / weather fields
- simulator scenario name / zone behavior enum
- zone_id identity alone
- stored profile condition string
- ML predictions
- TRAC traction / SID siding metrics
"""

from __future__ import annotations

import pandas as pd

from app.ml.rail.constants import LABEL_STRATEGY, PDM_LABEL_SCORE_THRESHOLD
from app.utilities.rail import health as rail_health

LABEL_COLUMN = "maintenance_label"
LABEL_SCORE_COLUMN = "maintenance_label_score"


def add_rail_labels(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic binary target and rule score."""
    if features is None or features.empty:
        out = features.copy() if features is not None else pd.DataFrame()
        out[LABEL_SCORE_COLUMN] = pd.Series(dtype="int64")
        out[LABEL_COLUMN] = pd.Series(dtype="int64")
        return out

    out = features.copy()
    score = pd.Series(0, index=out.index, dtype="int64")

    signal_ok = _numeric(out, "signal_ok")
    interlocking_ok = _numeric(out, "interlocking_ok")
    power_dev = _numeric(out, "power_deviation_frac")

    # Discrete offline — cite rail_health.DISCRETE_OFFLINE (strong positive).
    signal_offline = signal_ok.lt(rail_health.DISCRETE_OFFLINE).fillna(False)
    interlocking_offline = interlocking_ok.lt(rail_health.DISCRETE_OFFLINE).fillna(
        False
    )
    offline = signal_offline | interlocking_offline
    score += offline.astype(int) * 5
    # Dual discrete fault (signal AND interlocking) is stronger evidence.
    score += (signal_offline & interlocking_offline).astype(int) * 2

    # Power relative deviation — cite rail_health.POWER_REL_*
    score += power_dev.ge(rail_health.POWER_REL_CRITICAL).fillna(False).astype(int) * 4
    score += power_dev.ge(rail_health.POWER_REL_HIGH).fillna(False).astype(int) * 3
    score += power_dev.ge(rail_health.POWER_REL_WARN).fillna(False).astype(int) * 2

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
    "add_rail_labels",
    "label_distribution",
    "label_strategy_name",
]
