"""Road congestion Prophet forecasting — Phase R5.3 (isolated per segment).

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / FORECAST-ACCURACY STANDARD.

Pipeline::

    RoadCongestionDatasetBuilder / prepare_congestion_series
         ↓
    congestion_series_to_prophet_frame (ds, y)
         ↓
    train_road_prophet → app/ml/artifacts/prophet_road_congestion_{asset_id}.pkl
         ↓
    predict_road_prophet → RoadBaselineForecast (R5.2-compatible points)

Does not modify Road health, alerts, or other utility Prophet modules.
Seasonality is disabled for the current short/synthetic POC history.
"""

from __future__ import annotations

import logging
import math
import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml.artifacts import ARTIFACT_DIR, prophet_road_congestion_path
from app.ml.road.baselines import (
    RoadBaselineForecast,
    RoadForecastPoint,
    prepare_congestion_series,
)
from app.ml.road.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    HOLDOUT_FRACTION,
    MIN_HOLDOUT_POINTS,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PROPHET,
    MODEL_VERSION_ROAD_PROPHET,
    ROAD_SEGMENT_ASSET_ID_PREFIX,
    ROAD_UTILITY_KIND,
    SUPPORTED_ROAD_PROPHET_MODEL_VERSIONS,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness

logger = logging.getLogger(__name__)

_CONGESTION_LOW = 0.0
_CONGESTION_HIGH = 1.0
@dataclass
class RoadProphetArtifact:
    """Persisted per-segment Road Prophet model plus metadata."""

    model: Any
    model_version: str
    asset_id: str
    trained_at: datetime
    training_window: dict[str, Any]
    resample_freq: str
    target_metric: str = TARGET_METRIC_KEY
    utility_kind: str = ROAD_UTILITY_KIND
    zone_id: str | None = None
    training_metadata: dict[str, Any] | None = None


class RoadProphetError(Exception):
    """Base error for Road Prophet train/load/predict failures."""


class RoadProphetInsufficientHistoryError(RoadProphetError, ValueError):
    """Raised when readiness or point count is insufficient for training."""


class RoadProphetArtifactError(RoadProphetError, ValueError):
    """Raised for missing, corrupt, or incompatible artifacts."""


def congestion_series_to_prophet_frame(series: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a prepared congestion series ``[time, congestion_index]`` to Prophet
    ``[ds, y]``.

    Expects output of ``prepare_congestion_series`` (or equivalent). Drops nulls;
    averages duplicate ``ds``; strips timezone for Prophet's naive ``ds`` convention.
    """
    if series is None or series.empty:
        return pd.DataFrame(columns=["ds", "y"])

    frame = series.copy()
    if "time" not in frame.columns or TARGET_METRIC_KEY not in frame.columns:
        raise ValueError(
            f"Congestion series must include columns: time, {TARGET_METRIC_KEY}"
        )

    frame = frame[["time", TARGET_METRIC_KEY]].dropna()
    frame["ds"] = pd.to_datetime(frame["time"], utc=True).dt.tz_localize(None)
    frame["y"] = pd.to_numeric(frame[TARGET_METRIC_KEY], errors="coerce")
    frame = frame.dropna(subset=["ds", "y"])
    finite = frame["y"].map(lambda v: math.isfinite(float(v)))
    in_range = (frame["y"] >= _CONGESTION_LOW) & (frame["y"] <= _CONGESTION_HIGH)
    frame = frame.loc[finite & in_range].copy()
    frame = frame.sort_values("ds", kind="mergesort").reset_index(drop=True)
    frame = frame.groupby("ds", as_index=False)["y"].mean()
    return frame[["ds", "y"]]


def _build_prophet() -> Any:
    """
    Conservative POC Prophet — no daily/weekly/yearly seasonality.

    Short synthetic Road history cannot identify calendar seasonality; enabling
    daily merely because ``len(frame) >= 24`` would be misleading.
    """
    from prophet import Prophet

    return Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_mode="additive",
        interval_width=0.80,
    )


def train_road_prophet(
    history: pd.DataFrame,
    *,
    asset_id: str,
    readiness: RoadAssetDataReadiness | None = None,
    require_readiness: bool = True,
    resample_freq: str = DEFAULT_FORECAST_INTERVAL,
    zone_id: str | None = None,
    artifact_dir: Path | None = None,
    artifact_path: Path | None = None,
) -> RoadProphetArtifact:
    """
    Fit Prophet on one Road segment's congestion series and persist the artifact.

    Raises ``RoadProphetInsufficientHistoryError`` when readiness fails or the
    prepared series has fewer than ``MIN_TRAINING_POINTS_PROPHET`` points.
    """
    asset_id = _validate_asset_id(asset_id)
    if require_readiness:
        if readiness is None:
            raise RoadProphetInsufficientHistoryError(
                f"R5.1 readiness report is required to train Road Prophet for {asset_id}."
            )
        if readiness.asset_id != asset_id:
            raise RoadProphetInsufficientHistoryError(
                f"Readiness asset_id {readiness.asset_id!r} does not match {asset_id!r}."
            )
        if not readiness.sufficient_history:
            detail = readiness.explanation or "insufficient history"
            raise RoadProphetInsufficientHistoryError(
                f"R5.1 readiness failure for {asset_id}: {detail}"
            )

    series = prepare_congestion_series(history, asset_id=asset_id)
    if series.empty:
        raise RoadProphetInsufficientHistoryError(
            f"Empty congestion series for Road Prophet training: {asset_id}."
        )

    frame = congestion_series_to_prophet_frame(series)
    if len(frame) < MIN_TRAINING_POINTS_PROPHET:
        raise RoadProphetInsufficientHistoryError(
            f"Insufficient Road telemetry for Prophet training: {len(frame)} points "
            f"for {asset_id} (need at least {MIN_TRAINING_POINTS_PROPHET})."
        )

    validation_metrics, validation_note = _chronological_backtest(
        frame, resample_freq=resample_freq
    )

    model = _build_prophet()
    logger.info(
        "Training Road Prophet on %s congestion points for %s",
        len(frame),
        asset_id,
    )
    try:
        model.fit(frame)
    except Exception as exc:  # noqa: BLE001 — surface Prophet failures explicitly
        raise RoadProphetError(
            f"Prophet training failed for Road segment {asset_id}: {exc}"
        ) from exc

    span_seconds = 0.0
    if len(frame) >= 2:
        span_seconds = float((frame["ds"].iloc[-1] - frame["ds"].iloc[0]).total_seconds())

    resolved_zone = zone_id
    if resolved_zone is None and readiness is not None:
        resolved_zone = readiness.zone_id

    trained_at = datetime.now(timezone.utc)
    artifact = RoadProphetArtifact(
        model=model,
        model_version=MODEL_VERSION_ROAD_PROPHET,
        asset_id=asset_id,
        trained_at=trained_at,
        training_window={
            "start": frame["ds"].iloc[0].to_pydatetime().replace(tzinfo=timezone.utc),
            "end": frame["ds"].iloc[-1].to_pydatetime().replace(tzinfo=timezone.utc),
            "rows": int(len(frame)),
            "freq": resample_freq,
            "span_seconds": span_seconds,
        },
        resample_freq=resample_freq,
        target_metric=TARGET_METRIC_KEY,
        utility_kind=ROAD_UTILITY_KIND,
        zone_id=resolved_zone,
        training_metadata={
            "model_name": MODEL_ID_PROPHET,
            "model_id": MODEL_ID_PROPHET,
            "utility_kind": ROAD_UTILITY_KIND,
            "asset_id": asset_id,
            "target_metric": TARGET_METRIC_KEY,
            "assessment_kind": "congestion_forecast_model",
            "default_forecast_horizon": str(DEFAULT_FORECAST_HORIZON),
            "validation_metrics": validation_metrics,
            "validation_note": validation_note,
            "prophet": {
                "daily_seasonality": False,
                "weekly_seasonality": False,
                "yearly_seasonality": False,
                "interval_width": 0.80,
                "changepoint_prior_scale": 0.05,
                "seasonality_mode": "additive",
            },
        },
    )
    path = artifact_path or prophet_road_congestion_path(
        asset_id, directory=artifact_dir or ARTIFACT_DIR
    )
    save_road_prophet_artifact(artifact, path=path)
    return artifact


def save_road_prophet_artifact(
    artifact: RoadProphetArtifact,
    *,
    path: Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": artifact.model,
        "model_version": artifact.model_version,
        "asset_id": artifact.asset_id,
        "trained_at": artifact.trained_at,
        "training_window": artifact.training_window,
        "resample_freq": artifact.resample_freq,
        "target_metric": artifact.target_metric,
        "utility_kind": artifact.utility_kind,
        "zone_id": artifact.zone_id,
        "training_metadata": artifact.training_metadata or {},
    }
    with path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved Road Prophet artifact for %s → %s", artifact.asset_id, path)
    return path


def load_road_prophet_artifact(
    path: Path,
    *,
    expected_asset_id: str | None = None,
) -> RoadProphetArtifact:
    """
    Load a Road Prophet artifact.

    Raises ``RoadProphetArtifactError`` if missing, corrupt, or metadata mismatch.

    Required payload fields (no silent defaults)::

        asset_id, target_metric, utility_kind, model_version, model

    ``expected_asset_id`` remains optional for backward-compatible callers.
    R5.5 service/API integration MUST always supply ``expected_asset_id``.

    Incomplete / hand-edited artifacts that previously relied on metadata
    defaults will fail and require retraining via ``train_road_prophet``.
    """
    path = Path(path)
    if not path.exists():
        raise RoadProphetArtifactError(f"Road Prophet artifact not found: {path}")

    try:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise RoadProphetArtifactError(
            f"Corrupt or unreadable Road Prophet artifact: {path}"
        ) from exc

    if not isinstance(payload, dict) or "model" not in payload:
        raise RoadProphetArtifactError(
            f"Incompatible Road Prophet artifact payload: {path}"
        )

    asset_id = _require_payload_str(payload, "asset_id", path=path)
    if expected_asset_id is not None and asset_id != str(expected_asset_id):
        raise RoadProphetArtifactError(
            f"Road Prophet artifact asset mismatch: expected {expected_asset_id!r}, "
            f"found {asset_id!r} in {path}"
        )

    target = _require_payload_str(payload, "target_metric", path=path)
    if target != TARGET_METRIC_KEY:
        raise RoadProphetArtifactError(
            f"Road Prophet artifact target_metric mismatch: expected "
            f"{TARGET_METRIC_KEY!r}, found {target!r}"
        )

    utility = _require_payload_str(payload, "utility_kind", path=path)
    if utility != ROAD_UTILITY_KIND:
        raise RoadProphetArtifactError(
            f"Road Prophet artifact utility_kind mismatch: expected "
            f"{ROAD_UTILITY_KIND!r}, found {utility!r}"
        )

    model_version = _require_payload_str(payload, "model_version", path=path)
    if model_version not in SUPPORTED_ROAD_PROPHET_MODEL_VERSIONS:
        raise RoadProphetArtifactError(
            f"Unsupported Road Prophet model_version {model_version!r} in {path}. "
            f"Supported: {sorted(SUPPORTED_ROAD_PROPHET_MODEL_VERSIONS)}. "
            "Retrain the artifact with train_road_prophet."
        )

    return RoadProphetArtifact(
        model=payload["model"],
        model_version=model_version,
        asset_id=asset_id,
        trained_at=_as_utc(payload.get("trained_at")),
        training_window=dict(payload.get("training_window") or {}),
        resample_freq=str(payload.get("resample_freq") or DEFAULT_FORECAST_INTERVAL),
        target_metric=TARGET_METRIC_KEY,
        utility_kind=ROAD_UTILITY_KIND,
        zone_id=payload.get("zone_id"),
        training_metadata=dict(payload.get("training_metadata") or {}),
    )


def predict_road_prophet(
    artifact: RoadProphetArtifact,
    *,
    horizon: timedelta = DEFAULT_FORECAST_HORIZON,
    interval: str | None = None,
) -> RoadBaselineForecast:
    """
    Produce a future congestion forecast as an R5.2-compatible envelope.

    Points include optional ``predicted_lower`` / ``predicted_upper`` (clamped
    to ``[0, 1]`` with ``lower <= yhat <= upper``). Historical timestamps are
    excluded.
    """
    if horizon.total_seconds() <= 0:
        raise ValueError("horizon must be positive")

    freq = interval or artifact.resample_freq or DEFAULT_FORECAST_INTERVAL
    try:
        offset = pd.tseries.frequencies.to_offset(freq)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid forecast frequency: {freq!r}") from exc
    if offset is None:
        raise ValueError(f"Invalid forecast frequency: {freq!r}")

    n_periods = _periods_for_horizon(horizon, freq)
    generated = datetime.now(timezone.utc)
    horizon_label = _horizon_label(horizon, freq)

    history_end = artifact.training_window.get("end")
    origin = _as_utc(history_end) if history_end is not None else None

    try:
        future = artifact.model.make_future_dataframe(periods=n_periods, freq=freq)
        forecast = artifact.model.predict(future)
    except Exception as exc:  # noqa: BLE001
        raise RoadProphetError(
            f"Prophet inference failed for Road segment {artifact.asset_id}: {exc}"
        ) from exc

    if history_end is not None:
        end_ts = pd.Timestamp(history_end)
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert("UTC").tz_localize(None)
        else:
            end_ts = end_ts.tz_localize(None)
        forecast = forecast[forecast["ds"] > end_ts]

    if forecast.empty:
        return RoadBaselineForecast(
            asset_id=artifact.asset_id,
            model_id=MODEL_ID_PROPHET,
            status="insufficient_history",
            generated_at=generated,
            origin_time=origin,
            forecast_horizon=horizon_label,
            forecast_interval=freq,
            points=(),
            explanation="Prophet produced no future timestamps beyond training end.",
            source_observation_count=int(
                (artifact.training_window or {}).get("rows") or 0
            ),
        )

    points: list[RoadForecastPoint] = []
    for _, row in forecast.iterrows():
        ds = pd.Timestamp(row["ds"])
        if ds.tzinfo is None:
            ts = ds.to_pydatetime().replace(tzinfo=timezone.utc)
        else:
            ts = ds.tz_convert("UTC").to_pydatetime()
        yhat, ylow, yup = _clamp_interval(
            float(row["yhat"]),
            float(row["yhat_lower"]),
            float(row["yhat_upper"]),
        )
        points.append(
            RoadForecastPoint(
                asset_id=artifact.asset_id,
                timestamp=ts,
                horizon=_step_horizon_label(origin, ts) if origin else horizon_label,
                predicted_congestion=yhat,
                model_id=MODEL_ID_PROPHET,
                predicted_lower=ylow,
                predicted_upper=yup,
            )
        )

    points_sorted = tuple(sorted(points, key=lambda p: p.timestamp))
    return RoadBaselineForecast(
        asset_id=artifact.asset_id,
        model_id=MODEL_ID_PROPHET,
        status="ok",
        generated_at=generated,
        origin_time=origin,
        forecast_horizon=horizon_label,
        forecast_interval=freq,
        points=points_sorted,
        explanation=None,
        source_observation_count=int((artifact.training_window or {}).get("rows") or 0),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_asset_id(asset_id: str) -> str:
    """
    Model-level Road segment ID contract (no database).

    Accepts established ``RD-*`` segment identifiers. Rejects junctions
    (``JCT-*``), sibling-utility prefixes (e.g. ``POP-*``), and arbitrary IDs.
    Catalog/type enforcement remains in ``resolve_road_segment_asset_ids``.
    """
    raw = str(asset_id or "")
    aid = raw.strip()
    if not aid:
        raise ValueError("asset_id is required for Road Prophet")
    if aid != raw:
        raise ValueError(
            f"Invalid Road Prophet asset_id {raw!r}: leading/trailing whitespace "
            "is not allowed."
        )
    if any(ch.isspace() for ch in aid):
        raise ValueError(
            f"Invalid Road Prophet asset_id {aid!r}: whitespace is not allowed."
        )
    if aid.startswith("JCT-"):
        raise ValueError(
            f"Invalid Road Prophet asset_id {aid!r}: junctions are excluded "
            "(road_segment only)."
        )
    if not aid.startswith(ROAD_SEGMENT_ASSET_ID_PREFIX) or len(aid) <= len(
        ROAD_SEGMENT_ASSET_ID_PREFIX
    ):
        raise ValueError(
            f"Invalid Road Prophet asset_id {aid!r}: expected a Road segment "
            f"identifier starting with {ROAD_SEGMENT_ASSET_ID_PREFIX!r} "
            "(catalog/type validation remains in the loader/service layer)."
        )
    return aid


def _require_payload_str(payload: dict[str, Any], key: str, *, path: Path) -> str:
    if key not in payload:
        raise RoadProphetArtifactError(
            f"Road Prophet artifact missing required field {key!r}: {path}. "
            "Retrain with train_road_prophet."
        )
    value = payload[key]
    if value is None:
        raise RoadProphetArtifactError(
            f"Road Prophet artifact field {key!r} is null: {path}. "
            "Retrain with train_road_prophet."
        )
    text = str(value).strip()
    if not text:
        raise RoadProphetArtifactError(
            f"Road Prophet artifact field {key!r} is empty: {path}. "
            "Retrain with train_road_prophet."
        )
    return text


def _clamp_interval(yhat: float, ylow: float, yup: float) -> tuple[float, float, float]:
    def _c(v: float) -> float:
        if not math.isfinite(v):
            raise RoadProphetError(f"Non-finite Prophet prediction: {v!r}")
        return float(min(_CONGESTION_HIGH, max(_CONGESTION_LOW, v)))

    yhat_c = _c(yhat)
    ylow_c = _c(ylow)
    yup_c = _c(yup)
    ylow_c = min(ylow_c, yhat_c)
    yup_c = max(yup_c, yhat_c)
    return yhat_c, ylow_c, yup_c


def _chronological_backtest(
    frame: pd.DataFrame,
    *,
    resample_freq: str,
) -> tuple[dict[str, Any], str]:
    """
    Chronological holdout on the supplied training frame only.

    Predictions and actuals are aligned by ``ds`` timestamp (inner join).
    Positional pairing is not used. Empty join → empty metrics + note.
    """
    n = len(frame)
    holdout = max(MIN_HOLDOUT_POINTS, int(n * HOLDOUT_FRACTION))
    if n < MIN_TRAINING_POINTS_PROPHET + MIN_HOLDOUT_POINTS:
        return (
            {},
            (
                "insufficient history for chronological holdout "
                f"(n={n}; need at least "
                f"{MIN_TRAINING_POINTS_PROPHET + MIN_HOLDOUT_POINTS} for "
                "train+holdout validation). Training may still proceed when "
                "MIN_TRAINING_POINTS_PROPHET is met."
            ),
        )

    split = n - holdout
    train = frame.iloc[:split].copy()
    test = frame.iloc[split:].copy()
    if len(train) < MIN_TRAINING_POINTS_PROPHET:
        return {}, "insufficient train split for chronological holdout"

    try:
        model = _build_prophet()
        model.fit(train)
        future = model.make_future_dataframe(periods=len(test), freq=resample_freq)
        forecast = model.predict(future)
    except Exception:  # noqa: BLE001
        return {}, "prophet chronological holdout failed"

    end_train = train["ds"].iloc[-1]
    pred = (
        forecast[forecast["ds"] > end_train][["ds", "yhat"]]
        .drop_duplicates(subset=["ds"], keep="last")
        .copy()
    )
    test_frame = test[["ds", "y"]].drop_duplicates(subset=["ds"], keep="last").copy()
    merged = test_frame.merge(pred, on="ds", how="inner").sort_values(
        "ds", kind="mergesort"
    )
    if merged.empty:
        return (
            {},
            "no matching timestamps between holdout actuals and Prophet predictions",
        )

    y_true = merged["y"].to_numpy(dtype=float)
    y_hat = np.clip(
        merged["yhat"].to_numpy(dtype=float), _CONGESTION_LOW, _CONGESTION_HIGH
    )
    err = y_hat - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return (
        {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "holdout_rows": int(len(merged)),
            "train_rows": int(len(train)),
            "alignment": "timestamp_inner_join_on_ds",
            "note": (
                "Simulator/synthetic supervision; metrics are POC-only and not "
                "real-world traffic accuracy."
            ),
        },
        "chronological holdout (timestamp-aligned)",
    )


def _periods_for_horizon(horizon: timedelta, freq: str) -> int:
    delta = pd.tseries.frequencies.to_offset(freq)
    if delta is None:
        return max(1, int(round(horizon.total_seconds() / 60.0)))
    steps = pd.Timedelta(horizon) / pd.Timedelta(delta)
    return max(1, int(round(steps)))


def _horizon_label(horizon: timedelta, interval: str) -> str:
    hours = horizon.total_seconds() / 3600.0
    if abs(hours - round(hours)) < 1e-9:
        return f"{int(round(hours))}h @ {interval}"
    minutes = horizon.total_seconds() / 60.0
    return f"{minutes:g}min @ {interval}"


def _step_horizon_label(origin: datetime | None, timestamp: datetime) -> str:
    if origin is None:
        return "forecast"
    delta = _as_utc(timestamp) - _as_utc(origin)
    seconds = max(0.0, delta.total_seconds())
    if seconds % 3600 == 0 and seconds >= 3600:
        return f"{int(seconds // 3600)}h"
    if seconds % 60 == 0:
        return f"{int(seconds // 60)}min"
    return f"{int(seconds)}s"


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if value is None:
        return datetime.now(timezone.utc)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=timezone.utc)
    return ts.tz_convert("UTC").to_pydatetime()


__all__ = [
    "RoadProphetArtifact",
    "RoadProphetArtifactError",
    "RoadProphetError",
    "RoadProphetInsufficientHistoryError",
    "congestion_series_to_prophet_frame",
    "load_road_prophet_artifact",
    "predict_road_prophet",
    "save_road_prophet_artifact",
    "train_road_prophet",
]
