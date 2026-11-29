"""Road congestion baseline forecasts — persistence and moving average (R5.2).

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / FORECAST-ACCURACY STANDARD.

Baselines operate on chronological per-asset congestion series only.
They do not train artifacts, call Prophet/XGBoost, or feed Road health/alerts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd

from app.ml.road.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    DEFAULT_MA_WINDOW,
    HOLDOUT_FRACTION,
    MIN_HOLDOUT_POINTS,
    MIN_TRAIN_POINTS_FOR_EVAL,
    MODEL_ID_MOVING_AVERAGE,
    MODEL_ID_PERSISTENCE,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness

_CONGESTION_LOW = 0.0
_CONGESTION_HIGH = 1.0


@dataclass(frozen=True)
class RoadForecastPoint:
    """
    Single Road forecast point (R5.2 baselines / R5.3 Prophet).

    Optional ``predicted_lower`` / ``predicted_upper`` are additive for Prophet
    intervals. Baseline producers leave them ``None`` — consumers must tolerate
    missing bounds.
    """

    asset_id: str
    timestamp: datetime
    horizon: str
    predicted_congestion: float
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
class RoadBaselineForecast:
    """Forecast envelope for one asset and one baseline model."""

    asset_id: str
    model_id: str
    status: str  # ok | insufficient_history | invalid_input
    generated_at: datetime
    origin_time: datetime | None
    forecast_horizon: str
    forecast_interval: str
    points: tuple[RoadForecastPoint, ...] = ()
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


@dataclass(frozen=True)
class RoadBaselineEvaluation:
    """Chronological holdout metrics for one asset / baseline."""

    asset_id: str
    model_id: str
    status: str  # ok | insufficient_history | insufficient_data | invalid_input
    horizon_steps: int
    sample_count: int
    mae: float | None
    rmse: float | None
    train_rows: int = 0
    holdout_rows: int = 0
    explanation: str | None = None
    holdout_timestamps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoadBaselineComparison:
    """Paired persistence vs moving-average evaluation on identical holdout times."""

    asset_id: str
    status: str
    horizon_steps: int
    holdout_timestamps: tuple[str, ...]
    persistence: RoadBaselineEvaluation
    moving_average: RoadBaselineEvaluation
    explanation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "status": self.status,
            "horizon_steps": self.horizon_steps,
            "holdout_timestamps": list(self.holdout_timestamps),
            "persistence": self.persistence.to_dict(),
            "moving_average": self.moving_average.to_dict(),
            "explanation": self.explanation,
        }


def prepare_congestion_series(
    frame: pd.DataFrame,
    *,
    asset_id: str,
) -> pd.DataFrame:
    """
    Extract a chronological single-asset congestion series.

    Drops non-finite and out-of-range ``[0, 1]`` target values.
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
            f"Congestion series requires columns 'time' and '{TARGET_METRIC_KEY}'"
        )

    work["time"] = pd.to_datetime(work["time"], utc=True)
    work[TARGET_METRIC_KEY] = pd.to_numeric(work[TARGET_METRIC_KEY], errors="coerce")
    work = work.dropna(subset=["time", TARGET_METRIC_KEY])
    values = work[TARGET_METRIC_KEY].astype(float)
    finite = values.map(lambda v: math.isfinite(float(v)))
    in_range = (values >= _CONGESTION_LOW) & (values <= _CONGESTION_HIGH)
    work = work.loc[finite & in_range].copy()
    work[TARGET_METRIC_KEY] = work[TARGET_METRIC_KEY].astype(float)
    work["asset_id"] = str(asset_id)
    work = work.sort_values("time", kind="mergesort")
    # Duplicate timestamps → last observation wins (no invented mid-points).
    work = work.groupby("time", as_index=False).agg({TARGET_METRIC_KEY: "last", "asset_id": "last"})
    return work[["time", TARGET_METRIC_KEY, "asset_id"]].reset_index(drop=True)


def forecast_persistence(
    history: pd.DataFrame,
    *,
    asset_id: str,
    horizon: timedelta = DEFAULT_FORECAST_HORIZON,
    interval: str = DEFAULT_FORECAST_INTERVAL,
) -> RoadBaselineForecast:
    """
    Persistence baseline: hold the latest valid congestion constant over the horizon.
    """
    series = prepare_congestion_series(history, asset_id=asset_id)
    generated = _utcnow()
    horizon_label = _horizon_label(horizon, interval)

    if series.empty:
        return RoadBaselineForecast(
            asset_id=str(asset_id),
            model_id=MODEL_ID_PERSISTENCE,
            status="insufficient_history",
            generated_at=generated,
            origin_time=None,
            forecast_horizon=horizon_label,
            forecast_interval=interval,
            points=(),
            explanation="No valid congestion observations for persistence baseline.",
            source_observation_count=0,
        )

    origin = _as_utc(series["time"].iloc[-1].to_pydatetime())
    level = _clamp_congestion(float(series[TARGET_METRIC_KEY].iloc[-1]))
    timestamps = _future_timestamps(origin, horizon=horizon, interval=interval)
    points = tuple(
        RoadForecastPoint(
            asset_id=str(asset_id),
            timestamp=ts,
            horizon=_step_horizon_label(origin, ts),
            predicted_congestion=level,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for ts in timestamps
    )
    return RoadBaselineForecast(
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


def forecast_moving_average(
    history: pd.DataFrame,
    *,
    asset_id: str,
    window: int = DEFAULT_MA_WINDOW,
    horizon: timedelta = DEFAULT_FORECAST_HORIZON,
    interval: str = DEFAULT_FORECAST_INTERVAL,
) -> RoadBaselineForecast:
    """
    Moving-average baseline over the most recent ``window`` observations.

    Uses only past values ending at the series origin. Does not peek at future
    timestamps. Requires at least ``window`` valid observations.
    """
    series = prepare_congestion_series(history, asset_id=asset_id)
    generated = _utcnow()
    horizon_label = _horizon_label(horizon, interval)
    window = int(window)

    if window < 1:
        return RoadBaselineForecast(
            asset_id=str(asset_id),
            model_id=MODEL_ID_MOVING_AVERAGE,
            status="invalid_input",
            generated_at=generated,
            origin_time=None,
            forecast_horizon=horizon_label,
            forecast_interval=interval,
            points=(),
            explanation="Moving-average window must be >= 1.",
            source_observation_count=int(len(series)),
        )

    if len(series) < window:
        return RoadBaselineForecast(
            asset_id=str(asset_id),
            model_id=MODEL_ID_MOVING_AVERAGE,
            status="insufficient_history",
            generated_at=generated,
            origin_time=_as_utc(series["time"].iloc[-1].to_pydatetime())
            if len(series)
            else None,
            forecast_horizon=horizon_label,
            forecast_interval=interval,
            points=(),
            explanation=(
                f"Need at least {window} valid congestion observations for the "
                f"moving-average window; found {len(series)}."
            ),
            source_observation_count=int(len(series)),
        )

    origin = _as_utc(series["time"].iloc[-1].to_pydatetime())
    recent = series[TARGET_METRIC_KEY].iloc[-window:].astype(float)
    level = _clamp_congestion(float(recent.mean()))
    timestamps = _future_timestamps(origin, horizon=horizon, interval=interval)
    points = tuple(
        RoadForecastPoint(
            asset_id=str(asset_id),
            timestamp=ts,
            horizon=_step_horizon_label(origin, ts),
            predicted_congestion=level,
            model_id=MODEL_ID_MOVING_AVERAGE,
        )
        for ts in timestamps
    )
    return RoadBaselineForecast(
        asset_id=str(asset_id),
        model_id=MODEL_ID_MOVING_AVERAGE,
        status="ok",
        generated_at=generated,
        origin_time=origin,
        forecast_horizon=horizon_label,
        forecast_interval=interval,
        points=points,
        explanation=None,
        source_observation_count=int(len(series)),
    )


def evaluate_baselines_chronological(
    history: pd.DataFrame,
    *,
    asset_id: str,
    readiness: RoadAssetDataReadiness | None = None,
    require_readiness: bool = True,
    ma_window: int = DEFAULT_MA_WINDOW,
    horizon_steps: int = 1,
    holdout_fraction: float = HOLDOUT_FRACTION,
    min_holdout_points: int = MIN_HOLDOUT_POINTS,
    min_train_points: int = MIN_TRAIN_POINTS_FOR_EVAL,
) -> RoadBaselineComparison:
    """
    Walk-forward chronological evaluation for persistence and moving average.

    Holdout timestamps are identical for both baselines. Each prediction at
    holdout index ``i`` uses only observations strictly before the prediction
    target (train prefix ending at ``i - horizon_steps``).
    """
    series = prepare_congestion_series(history, asset_id=asset_id)
    horizon_steps = max(1, int(horizon_steps))
    ma_window = int(ma_window)

    if require_readiness:
        if readiness is None:
            return _blocked_comparison(
                asset_id,
                horizon_steps=horizon_steps,
                explanation=(
                    "R5.1 readiness report is required for live evaluation "
                    "(require_readiness=True) but was not provided."
                ),
                status="insufficient_history",
            )
        if not readiness.sufficient_history:
            detail = readiness.explanation or "Asset failed R5.1 readiness gate."
            return _blocked_comparison(
                asset_id,
                horizon_steps=horizon_steps,
                explanation=(
                    "R5.1 readiness failure prevents baseline evaluation. "
                    f"{detail}"
                ),
                status="insufficient_history",
            )

    n = len(series)
    if n < min_train_points + min_holdout_points:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            explanation=(
                f"Insufficient data for chronological evaluation: {n} valid points "
                f"(need at least {min_train_points + min_holdout_points})."
            ),
            status="insufficient_data",
        )

    holdout = max(min_holdout_points, int(n * holdout_fraction))
    split = n - holdout
    if split < min_train_points:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            explanation=(
                f"Insufficient train split for chronological evaluation: "
                f"train={split}, holdout={holdout}."
            ),
            status="insufficient_data",
        )

    # Holdout target indices: ensure i - horizon_steps >= 0 and i - horizon_steps < split
    # actually we use all history before target: origin index = i - horizon_steps
    holdout_indices = list(range(split, n))
    # For multi-step, target at i uses history[: i - horizon_steps + 1] last point as origin
    usable: list[int] = []
    for i in holdout_indices:
        origin_idx = i - horizon_steps
        if origin_idx < 0:
            continue
        # Need at least 1 point through origin for persistence; MA needs window ending at origin
        usable.append(i)

    if not usable:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            explanation="No holdout timestamps remain after horizon alignment.",
            status="insufficient_data",
        )

    y_true: list[float] = []
    y_persist: list[float] = []
    y_ma: list[float] = []
    holdout_ts: list[str] = []
    ma_skipped = 0

    for i in usable:
        origin_idx = i - horizon_steps
        hist = series.iloc[: origin_idx + 1]
        target_time = series["time"].iloc[i]
        actual = float(series[TARGET_METRIC_KEY].iloc[i])

        p_fc = forecast_persistence(
            hist,
            asset_id=asset_id,
            horizon=_steps_to_timedelta(horizon_steps, DEFAULT_FORECAST_INTERVAL),
            interval=DEFAULT_FORECAST_INTERVAL,
        )
        # For evaluation we need the prediction at exactly horizon_steps ahead —
        # use the persistence level directly (constant path).
        if p_fc.status != "ok" or not p_fc.points:
            persist_hat = _clamp_congestion(float(hist[TARGET_METRIC_KEY].iloc[-1]))
        else:
            # Pick the point matching horizon_steps when possible; else constant level.
            persist_hat = float(p_fc.points[min(horizon_steps, len(p_fc.points)) - 1].predicted_congestion)

        if len(hist) < ma_window:
            ma_skipped += 1
            continue

        m_fc = forecast_moving_average(
            hist,
            asset_id=asset_id,
            window=ma_window,
            horizon=_steps_to_timedelta(horizon_steps, DEFAULT_FORECAST_INTERVAL),
            interval=DEFAULT_FORECAST_INTERVAL,
        )
        if m_fc.status != "ok" or not m_fc.points:
            ma_skipped += 1
            continue
        ma_hat = float(m_fc.points[min(horizon_steps, len(m_fc.points)) - 1].predicted_congestion)

        y_true.append(actual)
        y_persist.append(persist_hat)
        y_ma.append(ma_hat)
        holdout_ts.append(_as_utc(target_time.to_pydatetime()).isoformat())

    if not y_true:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            explanation=(
                "No paired holdout predictions could be formed "
                f"(moving-average window={ma_window}, skipped={ma_skipped})."
            ),
            status="insufficient_data",
        )

    persist_metrics = _forecast_metrics(np.asarray(y_true), np.asarray(y_persist))
    ma_metrics = _forecast_metrics(np.asarray(y_true), np.asarray(y_ma))
    ts_tuple = tuple(holdout_ts)

    persist_eval = RoadBaselineEvaluation(
        asset_id=str(asset_id),
        model_id=MODEL_ID_PERSISTENCE,
        status="ok",
        horizon_steps=horizon_steps,
        sample_count=len(y_true),
        mae=persist_metrics["mae"],
        rmse=persist_metrics["rmse"],
        train_rows=split,
        holdout_rows=holdout,
        explanation="chronological walk-forward holdout",
        holdout_timestamps=ts_tuple,
    )
    ma_eval = RoadBaselineEvaluation(
        asset_id=str(asset_id),
        model_id=MODEL_ID_MOVING_AVERAGE,
        status="ok",
        horizon_steps=horizon_steps,
        sample_count=len(y_true),
        mae=ma_metrics["mae"],
        rmse=ma_metrics["rmse"],
        train_rows=split,
        holdout_rows=holdout,
        explanation="chronological walk-forward holdout",
        holdout_timestamps=ts_tuple,
    )
    return RoadBaselineComparison(
        asset_id=str(asset_id),
        status="ok",
        horizon_steps=horizon_steps,
        holdout_timestamps=ts_tuple,
        persistence=persist_eval,
        moving_average=ma_eval,
        explanation=None,
    )


def evaluate_panel_baselines(
    panel: pd.DataFrame,
    *,
    readiness_by_asset: dict[str, RoadAssetDataReadiness] | None = None,
    require_readiness: bool = True,
    asset_ids: Sequence[str] | None = None,
    ma_window: int = DEFAULT_MA_WINDOW,
    horizon_steps: int = 1,
) -> list[RoadBaselineComparison]:
    """
    Evaluate each road segment independently.

    Assets are never mixed. Failed/insufficient assets return explicit statuses
    and are not silently omitted.
    """
    if panel is None or panel.empty:
        ids = list(asset_ids or [])
        if not ids and readiness_by_asset:
            ids = list(readiness_by_asset.keys())
        return [
            _blocked_comparison(
                aid,
                horizon_steps=horizon_steps,
                explanation="Empty congestion panel.",
                status="insufficient_data",
            )
            for aid in ids
        ]

    if asset_ids is None:
        if "asset_id" not in panel.columns:
            raise ValueError("Panel must include asset_id for multi-asset evaluation")
        asset_ids = sorted({str(a) for a in panel["asset_id"].tolist()})

    results: list[RoadBaselineComparison] = []
    for aid in asset_ids:
        readiness = None
        if readiness_by_asset is not None:
            readiness = readiness_by_asset.get(str(aid))
        results.append(
            evaluate_baselines_chronological(
                panel,
                asset_id=str(aid),
                readiness=readiness,
                require_readiness=require_readiness,
                ma_window=ma_window,
                horizon_steps=horizon_steps,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _blocked_comparison(
    asset_id: str,
    *,
    horizon_steps: int,
    explanation: str,
    status: str,
) -> RoadBaselineComparison:
    empty = RoadBaselineEvaluation(
        asset_id=str(asset_id),
        model_id=MODEL_ID_PERSISTENCE,
        status=status,
        horizon_steps=horizon_steps,
        sample_count=0,
        mae=None,
        rmse=None,
        explanation=explanation,
    )
    empty_ma = RoadBaselineEvaluation(
        asset_id=str(asset_id),
        model_id=MODEL_ID_MOVING_AVERAGE,
        status=status,
        horizon_steps=horizon_steps,
        sample_count=0,
        mae=None,
        rmse=None,
        explanation=explanation,
    )
    return RoadBaselineComparison(
        asset_id=str(asset_id),
        status=status,
        horizon_steps=horizon_steps,
        holdout_timestamps=(),
        persistence=empty,
        moving_average=empty_ma,
        explanation=explanation,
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
    # Exclusive of origin: first point is one interval after last observation.
    start = origin + pd.tseries.frequencies.to_offset(interval)
    end = origin + horizon
    index = pd.date_range(start=start, end=end, freq=interval, tz="UTC")
    # If end lands exactly on a step, include it; ensure at least one point.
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


def _steps_to_timedelta(steps: int, interval: str) -> timedelta:
    offset = pd.tseries.frequencies.to_offset(interval)
    # pandas DateOffset → approximate via timestamp math
    base = pd.Timestamp("2020-01-01", tz="UTC")
    end = base + steps * offset
    return end.to_pydatetime() - base.to_pydatetime()


def _clamp_congestion(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite congestion prediction: {value!r}")
    return float(min(_CONGESTION_HIGH, max(_CONGESTION_LOW, value)))


def _forecast_metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    err = y_hat - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return {"mae": round(mae, 6), "rmse": round(rmse, 6)}


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


__all__ = [
    "RoadBaselineComparison",
    "RoadBaselineEvaluation",
    "RoadBaselineForecast",
    "RoadForecastPoint",
    "evaluate_baselines_chronological",
    "evaluate_panel_baselines",
    "forecast_moving_average",
    "forecast_persistence",
    "prepare_congestion_series",
]
