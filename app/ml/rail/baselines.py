"""Rail traction-load baseline forecasts — persistence (U4.13.2).

POC ASSUMPTION — NOT CENELEC / RAMS / EN 50126 / FORECAST-ACCURACY STANDARD.

Baselines operate on chronological per-asset traction_load_pct series only.
They do not train artifacts, call Prophet/XGBoost, or feed Rail health/alerts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from app.ml.rail.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    MODEL_ID_PERSISTENCE,
    TARGET_METRIC_KEY,
    TRACTION_LOAD_HIGH,
    TRACTION_LOAD_LOW,
)


@dataclass(frozen=True)
class RailForecastPoint:
    """Single Rail traction load forecast point (Persistence / Prophet)."""

    asset_id: str
    timestamp: datetime
    horizon: str
    predicted_traction_load_pct: float
    model_id: str
    predicted_lower: float | None = None
    predicted_upper: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        ts = payload["timestamp"]
        if isinstance(ts, datetime):
            payload["timestamp"] = ts.isoformat()
        return payload


@dataclass(frozen=True)
class RailBaselineForecast:
    """Forecast envelope for one traction substation and one baseline/model."""

    asset_id: str
    model_id: str
    status: str  # ok | insufficient_history | invalid_input
    generated_at: datetime
    origin_time: datetime | None
    forecast_horizon: str
    forecast_interval: str
    points: tuple[RailForecastPoint, ...] = ()
    explanation: str | None = None
    source_observation_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "model_id": self.model_id,
            "status": self.status,
            "generated_at": self.generated_at.isoformat(),
            "origin_time": self.origin_time.isoformat() if self.origin_time else None,
            "forecast_horizon": self.forecast_horizon,
            "forecast_interval": self.forecast_interval,
            "points": [p.to_dict() for p in self.points],
            "explanation": self.explanation,
            "source_observation_count": self.source_observation_count,
        }


def prepare_traction_load_series(
    frame: pd.DataFrame,
    *,
    asset_id: str,
) -> pd.DataFrame:
    """
    Extract a chronological single-asset traction load series.

    Drops non-finite and out-of-range ``[0, 100]`` target values.
    Does not invent timestamps or interpolate gaps.
    """
    empty = pd.DataFrame(columns=["time", TARGET_METRIC_KEY, "asset_id"])
    if frame is None or frame.empty:
        return empty

    work = frame.copy()
    if "asset_id" in work.columns:
        work = work[work["asset_id"].astype(str) == str(asset_id)].copy()
    if work.empty:
        return empty

    if "time" not in work.columns and "recorded_at" in work.columns:
        work = work.rename(columns={"recorded_at": "time"})
    if "time" not in work.columns or TARGET_METRIC_KEY not in work.columns:
        raise ValueError(
            f"Traction load series requires columns 'time' and '{TARGET_METRIC_KEY}'"
        )

    work["time"] = pd.to_datetime(work["time"], utc=True)
    work[TARGET_METRIC_KEY] = pd.to_numeric(work[TARGET_METRIC_KEY], errors="coerce")
    work = work.dropna(subset=["time", TARGET_METRIC_KEY])
    values = work[TARGET_METRIC_KEY].astype(float)
    finite = values.map(lambda v: math.isfinite(float(v)))
    in_range = (values >= TRACTION_LOAD_LOW) & (values <= TRACTION_LOAD_HIGH)
    work = work.loc[finite & in_range].copy()
    work[TARGET_METRIC_KEY] = work[TARGET_METRIC_KEY].astype(float)
    work["asset_id"] = str(asset_id)
    work = work.sort_values("time", kind="mergesort")
    work = work.groupby("time", as_index=False).agg(
        {TARGET_METRIC_KEY: "last", "asset_id": "last"}
    )
    return work[["time", TARGET_METRIC_KEY, "asset_id"]].reset_index(drop=True)


def forecast_persistence(
    history: pd.DataFrame,
    *,
    asset_id: str,
    horizon: timedelta = DEFAULT_FORECAST_HORIZON,
    interval: str = DEFAULT_FORECAST_INTERVAL,
) -> RailBaselineForecast:
    """
    Persistence baseline: hold the latest valid traction_load_pct constant over the horizon.
    """
    series = prepare_traction_load_series(history, asset_id=asset_id)
    generated = _utcnow()
    horizon_label = _horizon_label(horizon, interval)

    if series.empty:
        return RailBaselineForecast(
            asset_id=str(asset_id),
            model_id=MODEL_ID_PERSISTENCE,
            status="insufficient_history",
            generated_at=generated,
            origin_time=None,
            forecast_horizon=horizon_label,
            forecast_interval=interval,
            points=(),
            explanation="No valid traction load observations for persistence baseline.",
            source_observation_count=0,
        )

    origin = _as_utc(series["time"].iloc[-1].to_pydatetime())
    level = _clamp_traction_load(float(series[TARGET_METRIC_KEY].iloc[-1]))
    timestamps = _future_timestamps(origin, horizon=horizon, interval=interval)
    points = tuple(
        RailForecastPoint(
            asset_id=str(asset_id),
            timestamp=ts,
            horizon=_step_horizon_label(origin, ts),
            predicted_traction_load_pct=level,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for ts in timestamps
    )
    return RailBaselineForecast(
        asset_id=str(asset_id),
        model_id=MODEL_ID_PERSISTENCE,
        status="ok",
        generated_at=generated,
        origin_time=origin,
        forecast_horizon=horizon_label,
        forecast_interval=interval,
        points=points,
        explanation=None,
        source_observation_count=int(len(series)),
    )


def _future_timestamps(
    origin: datetime,
    *,
    horizon: timedelta,
    interval: str,
) -> list[datetime]:
    origin = _as_utc(origin)
    if horizon.total_seconds() <= 0:
        raise ValueError("horizon must be positive")
    start = origin + pd.tseries.frequencies.to_offset(interval)
    end = origin + horizon
    index = pd.date_range(start=start, end=end, freq=interval, tz="UTC")
    if len(index) == 0:
        index = pd.DatetimeIndex([start])
    return [_as_utc(ts.to_pydatetime()) for ts in index]


def _horizon_label(horizon: timedelta, interval: str) -> str:
    hours = horizon.total_seconds() / 3600.0
    if abs(hours - round(hours)) < 1e-9:
        return f"{int(round(hours))}h @ {interval}"
    minutes = horizon.total_seconds() / 60.0
    return f"{minutes:g}min @ {interval}"


def _step_horizon_label(origin: datetime, timestamp: datetime) -> str:
    delta = _as_utc(timestamp) - _as_utc(origin)
    seconds = max(0.0, delta.total_seconds())
    if seconds % 3600 == 0 and seconds >= 3600:
        return f"{int(seconds // 3600)}h"
    if seconds % 60 == 0:
        return f"{int(seconds // 60)}min"
    return f"{int(seconds)}s"


def _clamp_traction_load(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite traction load prediction: {value!r}")
    return float(min(TRACTION_LOAD_HIGH, max(TRACTION_LOAD_LOW, value)))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


__all__ = [
    "RailBaselineForecast",
    "RailForecastPoint",
    "forecast_persistence",
    "prepare_traction_load_series",
]
