"""Renewables generation baseline forecasts — persistence (U2.13.2).

POC ASSUMPTION — NOT PLANT-METERING / FORECAST-ACCURACY STANDARD.

Baselines operate on chronological per-asset active_power_kw series only.
They do not train artifacts, call Prophet/XGBoost, or feed Renewables health/alerts.
INV / inverter_station assets are out of scope.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from app.ml.renewables.constants import (
    ACTIVE_POWER_KW_HIGH,
    ACTIVE_POWER_KW_LOW,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    MODEL_ID_PERSISTENCE,
    TARGET_METRIC_KEY,
)


@dataclass(frozen=True)
class RenewablesForecastPoint:
    """Single Renewables active-power forecast point (Persistence / Prophet)."""

    asset_id: str
    timestamp: datetime
    horizon: str
    predicted_active_power_kw: float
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
class RenewablesBaselineForecast:
    """Forecast envelope for one generation asset and one baseline/model."""

    asset_id: str
    model_id: str
    status: str  # ok | insufficient_history | invalid_input
    generated_at: datetime
    origin_time: datetime | None
    forecast_horizon: str
    forecast_interval: str
    points: tuple[RenewablesForecastPoint, ...] = ()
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


def prepare_active_power_series(
    frame: pd.DataFrame,
    *,
    asset_id: str,
) -> pd.DataFrame:
    """
    Extract a chronological single-asset active_power_kw series.

    Drops non-finite and out-of-range ``[ACTIVE_POWER_KW_LOW, ACTIVE_POWER_KW_HIGH]``
    target values (POC clamp — not plant nameplate). Does not invent timestamps
    or interpolate gaps.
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
            f"Active power series requires columns 'time' and '{TARGET_METRIC_KEY}'"
        )

    work["time"] = pd.to_datetime(work["time"], utc=True)
    work[TARGET_METRIC_KEY] = pd.to_numeric(work[TARGET_METRIC_KEY], errors="coerce")
    work = work.dropna(subset=["time", TARGET_METRIC_KEY])
    values = work[TARGET_METRIC_KEY].astype(float)
    finite = values.map(lambda v: math.isfinite(float(v)))
    in_range = (values >= ACTIVE_POWER_KW_LOW) & (values <= ACTIVE_POWER_KW_HIGH)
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
) -> RenewablesBaselineForecast:
    """
    Persistence baseline: hold the latest valid active_power_kw constant over the horizon.
    """
    series = prepare_active_power_series(history, asset_id=asset_id)
    generated = _utcnow()
    horizon_label = _horizon_label(horizon, interval)

    if series.empty:
        return RenewablesBaselineForecast(
            asset_id=str(asset_id),
            model_id=MODEL_ID_PERSISTENCE,
            status="insufficient_history",
            generated_at=generated,
            origin_time=None,
            forecast_horizon=horizon_label,
            forecast_interval=interval,
            points=(),
            explanation=(
                "No valid Renewables active_power_kw observations for "
                "persistence baseline."
            ),
            source_observation_count=0,
        )

    origin = _as_utc(series["time"].iloc[-1].to_pydatetime())
    level = _clamp_active_power(float(series[TARGET_METRIC_KEY].iloc[-1]))
    timestamps = _future_timestamps(origin, horizon=horizon, interval=interval)
    points = tuple(
        RenewablesForecastPoint(
            asset_id=str(asset_id),
            timestamp=ts,
            horizon=_step_horizon_label(origin, ts),
            predicted_active_power_kw=level,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for ts in timestamps
    )
    return RenewablesBaselineForecast(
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


def _clamp_active_power(value: float) -> float:
    """POC clamp to [0, 1000] kW — not a plant nameplate claim."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite active_power_kw prediction: {value!r}")
    return float(min(ACTIVE_POWER_KW_HIGH, max(ACTIVE_POWER_KW_LOW, value)))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


__all__ = [
    "RenewablesBaselineForecast",
    "RenewablesForecastPoint",
    "forecast_persistence",
    "prepare_active_power_series",
]
