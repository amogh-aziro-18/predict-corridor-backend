"""Buildings HVAC load Prophet forecasting — Phase U1.13.2 (isolated per plant).

POC ASSUMPTION — NOT FACILITIES-ENGINEERING / FORECAST-ACCURACY STANDARD.

Pipeline::

    BuildingsHvacDatasetBuilder / prepare_hvac_load_series
         ↓
    hvac_load_series_to_prophet_frame (ds, y)
         ↓
    train_buildings_hvac_prophet → prophet_buildings_hvac_load_{asset_id}.pkl
         ↓
    predict_buildings_hvac_prophet → BuildingsBaselineForecast

Does not modify Buildings health, alerts, or other utility Prophet modules.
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

from app.ml.artifacts import ARTIFACT_DIR, prophet_buildings_hvac_load_path
from app.ml.buildings.baselines import (
    BuildingsBaselineForecast,
    BuildingsForecastPoint,
    prepare_hvac_load_series,
)
from app.ml.buildings.constants import (
    BUILDINGS_UTILITY_KIND,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    HOLDOUT_FRACTION,
    HVAC_LOAD_HIGH,
    HVAC_LOAD_LOW,
    HVAC_PLANT_ASSET_ID_PREFIX,
    MIN_HOLDOUT_POINTS,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PROPHET,
    MODEL_VERSION_BUILDINGS_PROPHET,
    SUPPORTED_BUILDINGS_PROPHET_MODEL_VERSIONS,
    TARGET_METRIC_KEY,
)
from app.ml.buildings.dataset import BuildingsHvacDataReadiness

logger = logging.getLogger(__name__)


@dataclass
class BuildingsProphetArtifact:
    """Persisted per-HVAC Buildings Prophet model plus metadata."""

    model: Any
    model_version: str
    asset_id: str
    trained_at: datetime
    training_window: dict[str, Any]
    resample_freq: str
    target_metric: str = TARGET_METRIC_KEY
    utility_kind: str = BUILDINGS_UTILITY_KIND
    zone_id: str | None = None
    training_metadata: dict[str, Any] | None = None


class BuildingsProphetError(Exception):
    """Base error for Buildings Prophet train/load/predict failures."""


class BuildingsProphetInsufficientHistoryError(BuildingsProphetError, ValueError):
    """Raised when readiness or point count is insufficient for training."""


class BuildingsProphetArtifactError(BuildingsProphetError, ValueError):
    """Raised for missing, corrupt, or incompatible artifacts."""


def hvac_load_series_to_prophet_frame(series: pd.DataFrame) -> pd.DataFrame:
    """Convert prepared HVAC load series ``[time, hvac_load_pct]`` to Prophet ``[ds, y]``."""
    if series is None or series.empty:
        return pd.DataFrame(columns=["ds", "y"])

    frame = series.copy()
    if "time" not in frame.columns or TARGET_METRIC_KEY not in frame.columns:
        raise ValueError(
            f"HVAC load series must include columns: time, {TARGET_METRIC_KEY}"
        )

    frame = frame[["time", TARGET_METRIC_KEY]].dropna()
    frame["ds"] = pd.to_datetime(frame["time"], utc=True).dt.tz_localize(None)
    frame["y"] = pd.to_numeric(frame[TARGET_METRIC_KEY], errors="coerce")
    frame = frame.dropna(subset=["ds", "y"])
    finite = frame["y"].map(lambda v: math.isfinite(float(v)))
    in_range = (frame["y"] >= HVAC_LOAD_LOW) & (frame["y"] <= HVAC_LOAD_HIGH)
    frame = frame.loc[finite & in_range].copy()
    frame = frame.sort_values("ds", kind="mergesort").reset_index(drop=True)
    frame = frame.groupby("ds", as_index=False)["y"].mean()
    return frame[["ds", "y"]]


def _build_prophet() -> Any:
    """Conservative POC Prophet — no daily/weekly/yearly seasonality (Road note)."""
    from prophet import Prophet

    return Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_mode="additive",
        interval_width=0.80,
    )


def train_buildings_hvac_prophet(
    history: pd.DataFrame,
    *,
    asset_id: str,
    readiness: BuildingsHvacDataReadiness | None = None,
    require_readiness: bool = True,
    resample_freq: str = DEFAULT_FORECAST_INTERVAL,
    zone_id: str | None = None,
    artifact_dir: Path | None = None,
    artifact_path: Path | None = None,
) -> BuildingsProphetArtifact:
    """Fit Prophet on one HVAC plant's load series and persist the artifact."""
    asset_id = _validate_asset_id(asset_id)
    if require_readiness:
        if readiness is None:
            raise BuildingsProphetInsufficientHistoryError(
                f"U1.13.1 readiness report is required to train Buildings Prophet for {asset_id}."
            )
        if readiness.asset_id != asset_id:
            raise BuildingsProphetInsufficientHistoryError(
                f"Readiness asset_id {readiness.asset_id!r} does not match {asset_id!r}."
            )
        if not readiness.sufficient_history:
            detail = readiness.explanation or "insufficient history"
            raise BuildingsProphetInsufficientHistoryError(
                f"U1.13.1 readiness failure for {asset_id}: {detail}"
            )

    series = prepare_hvac_load_series(history, asset_id=asset_id)
    if series.empty:
        raise BuildingsProphetInsufficientHistoryError(
            f"Empty HVAC load series for Buildings Prophet training: {asset_id}."
        )

    frame = hvac_load_series_to_prophet_frame(series)
    if len(frame) < MIN_TRAINING_POINTS_PROPHET:
        raise BuildingsProphetInsufficientHistoryError(
            f"Insufficient Buildings telemetry for Prophet training: {len(frame)} points "
            f"for {asset_id} (need at least {MIN_TRAINING_POINTS_PROPHET})."
        )

    validation_metrics, validation_note = _chronological_backtest(
        frame, resample_freq=resample_freq
    )

    model = _build_prophet()
    logger.info(
        "Training Buildings Prophet on %s HVAC load points for %s",
        len(frame),
        asset_id,
    )
    try:
        model.fit(frame)
    except Exception as exc:  # noqa: BLE001
        raise BuildingsProphetError(
            f"Prophet training failed for Buildings HVAC {asset_id}: {exc}"
        ) from exc

    span_seconds = 0.0
    if len(frame) >= 2:
        span_seconds = float((frame["ds"].iloc[-1] - frame["ds"].iloc[0]).total_seconds())

    resolved_zone = zone_id
    if resolved_zone is None and readiness is not None:
        resolved_zone = readiness.zone_id

    trained_at = datetime.now(timezone.utc)
    artifact = BuildingsProphetArtifact(
        model=model,
        model_version=MODEL_VERSION_BUILDINGS_PROPHET,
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
        utility_kind=BUILDINGS_UTILITY_KIND,
        zone_id=resolved_zone,
        training_metadata={
            "model_name": MODEL_ID_PROPHET,
            "model_id": MODEL_ID_PROPHET,
            "utility_kind": BUILDINGS_UTILITY_KIND,
            "asset_id": asset_id,
            "target_metric": TARGET_METRIC_KEY,
            "assessment_kind": "hvac_load_forecast_model",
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
    path = artifact_path or prophet_buildings_hvac_load_path(
        asset_id, directory=artifact_dir or ARTIFACT_DIR
    )
    save_buildings_hvac_prophet_artifact(artifact, path=path)
    return artifact


def save_buildings_hvac_prophet_artifact(
    artifact: BuildingsProphetArtifact,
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
    logger.info(
        "Saved Buildings Prophet artifact for %s → %s", artifact.asset_id, path
    )
    return path


def load_buildings_hvac_prophet_artifact(
    path: Path,
    *,
    expected_asset_id: str | None = None,
) -> BuildingsProphetArtifact:
    """Load a Buildings HVAC Prophet artifact (strict metadata)."""
    path = Path(path)
    if not path.exists():
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact not found: {path}"
        )

    try:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise BuildingsProphetArtifactError(
            f"Corrupt or unreadable Buildings Prophet artifact: {path}"
        ) from exc

    if not isinstance(payload, dict) or "model" not in payload:
        raise BuildingsProphetArtifactError(
            f"Incompatible Buildings Prophet artifact payload: {path}"
        )

    asset_id = _require_payload_str(payload, "asset_id", path=path)
    if expected_asset_id is not None and asset_id != str(expected_asset_id):
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact asset mismatch: expected {expected_asset_id!r}, "
            f"found {asset_id!r} in {path}"
        )

    target = _require_payload_str(payload, "target_metric", path=path)
    if target != TARGET_METRIC_KEY:
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact target_metric mismatch: expected "
            f"{TARGET_METRIC_KEY!r}, found {target!r}"
        )

    utility = _require_payload_str(payload, "utility_kind", path=path)
    if utility != BUILDINGS_UTILITY_KIND:
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact utility_kind mismatch: expected "
            f"{BUILDINGS_UTILITY_KIND!r}, found {utility!r}"
        )

    model_version = _require_payload_str(payload, "model_version", path=path)
    if model_version not in SUPPORTED_BUILDINGS_PROPHET_MODEL_VERSIONS:
        raise BuildingsProphetArtifactError(
            f"Unsupported Buildings Prophet model_version {model_version!r} in {path}. "
            f"Supported: {sorted(SUPPORTED_BUILDINGS_PROPHET_MODEL_VERSIONS)}. "
            "Retrain the artifact with train_buildings_hvac_prophet."
        )

    return BuildingsProphetArtifact(
        model=payload["model"],
        model_version=model_version,
        asset_id=asset_id,
        trained_at=_as_utc(payload.get("trained_at")),
        training_window=dict(payload.get("training_window") or {}),
        resample_freq=str(payload.get("resample_freq") or DEFAULT_FORECAST_INTERVAL),
        target_metric=TARGET_METRIC_KEY,
        utility_kind=BUILDINGS_UTILITY_KIND,
        zone_id=payload.get("zone_id"),
        training_metadata=dict(payload.get("training_metadata") or {}),
    )


def predict_buildings_hvac_prophet(
    artifact: BuildingsProphetArtifact,
    *,
    horizon: timedelta = DEFAULT_FORECAST_HORIZON,
    interval: str | None = None,
) -> BuildingsBaselineForecast:
    """Produce a future HVAC load forecast; predictions clamped to [0, 100]."""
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
        raise BuildingsProphetError(
            f"Prophet inference failed for Buildings HVAC {artifact.asset_id}: {exc}"
        ) from exc

    if history_end is not None:
        end_ts = pd.Timestamp(history_end)
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert("UTC").tz_localize(None)
        else:
            end_ts = end_ts.tz_localize(None)
        forecast = forecast[forecast["ds"] > end_ts]

    if forecast.empty:
        return BuildingsBaselineForecast(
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

    points: list[BuildingsForecastPoint] = []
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
            BuildingsForecastPoint(
                asset_id=artifact.asset_id,
                timestamp=ts,
                horizon=_step_horizon_label(origin, ts) if origin else horizon_label,
                predicted_hvac_load_pct=yhat,
                model_id=MODEL_ID_PROPHET,
                predicted_lower=ylow,
                predicted_upper=yup,
            )
        )

    points_sorted = tuple(sorted(points, key=lambda p: p.timestamp))
    return BuildingsBaselineForecast(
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


def _validate_asset_id(asset_id: str) -> str:
    raw = str(asset_id or "")
    aid = raw.strip()
    if not aid:
        raise ValueError("asset_id is required for Buildings Prophet")
    if aid != raw:
        raise ValueError(
            f"Invalid Buildings Prophet asset_id {raw!r}: leading/trailing whitespace "
            "is not allowed."
        )
    if any(ch.isspace() for ch in aid):
        raise ValueError(
            f"Invalid Buildings Prophet asset_id {aid!r}: whitespace is not allowed."
        )
    if aid.startswith(("ADM-", "FIRE-", "UTIL-")):
        raise ValueError(
            f"Invalid Buildings Prophet asset_id {aid!r}: admin/fire/util excluded "
            "(hvac_plant only)."
        )
    if not aid.startswith(HVAC_PLANT_ASSET_ID_PREFIX) or len(aid) <= len(
        HVAC_PLANT_ASSET_ID_PREFIX
    ):
        raise ValueError(
            f"Invalid Buildings Prophet asset_id {aid!r}: expected an HVAC plant "
            f"identifier starting with {HVAC_PLANT_ASSET_ID_PREFIX!r}."
        )
    return aid


def _require_payload_str(payload: dict[str, Any], key: str, *, path: Path) -> str:
    if key not in payload:
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact missing required field {key!r}: {path}. "
            "Retrain with train_buildings_hvac_prophet."
        )
    value = payload[key]
    if value is None:
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact field {key!r} is null: {path}. "
            "Retrain with train_buildings_hvac_prophet."
        )
    text = str(value).strip()
    if not text:
        raise BuildingsProphetArtifactError(
            f"Buildings Prophet artifact field {key!r} is empty: {path}. "
            "Retrain with train_buildings_hvac_prophet."
        )
    return text


def _clamp_interval(yhat: float, ylow: float, yup: float) -> tuple[float, float, float]:
    def _c(v: float) -> float:
        if not math.isfinite(v):
            raise BuildingsProphetError(f"Non-finite Prophet prediction: {v!r}")
        return float(min(HVAC_LOAD_HIGH, max(HVAC_LOAD_LOW, v)))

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
        merged["yhat"].to_numpy(dtype=float), HVAC_LOAD_LOW, HVAC_LOAD_HIGH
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
                "real-world facilities accuracy."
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
    "BuildingsProphetArtifact",
    "BuildingsProphetArtifactError",
    "BuildingsProphetError",
    "BuildingsProphetInsufficientHistoryError",
    "hvac_load_series_to_prophet_frame",
    "load_buildings_hvac_prophet_artifact",
    "predict_buildings_hvac_prophet",
    "save_buildings_hvac_prophet_artifact",
    "train_buildings_hvac_prophet",
]
