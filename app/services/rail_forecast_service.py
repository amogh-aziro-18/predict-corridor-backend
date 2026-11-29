"""
Rail traction load forecast service — Phase U4.13.2.

Asset-scoped orchestration over U4.13.1–U4.13.2 Rail ML. Does not retrain
on ordinary predict requests. Does not modify Rail health/alerts.
Forecasts ``traction_substation`` (TRAC-*) only — SIG/SID are rejected.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.api.schemas.rail_forecast import (
    RailActualTractionLoadPointOut,
    RailForecastConfidenceOut,
    RailForecastModelStatusListOut,
    RailForecastModelStatusOut,
    RailForecastPointOut,
    RailForecastReadinessOut,
    RailForecastTrainOut,
    RailTractionLoadForecastOut,
)
from app.core.errors import NotFoundError, ValidationAppError
from app.ml.artifacts import prophet_rail_traction_load_path
from app.ml.rail.baselines import (
    forecast_persistence,
    prepare_traction_load_series,
)
from app.ml.rail.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    MIN_SPAN_FOR_POC_READY,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RAIL_PROPHET,
    RAIL_UTILITY_KIND,
    TARGET_METRIC_KEY,
    TRACTION_SUBSTATION_ASSET_TYPE,
)
from app.ml.rail.dataset import RailTractionDataReadiness, RailTractionDatasetBuilder
from app.ml.rail.loader import resolve_traction_substation_asset_ids
from app.ml.rail.prophet_model import (
    RailProphetArtifactError,
    RailProphetError,
    RailProphetInsufficientHistoryError,
    load_rail_traction_prophet_artifact,
    predict_rail_traction_prophet,
    train_rail_traction_prophet,
)

_POC_NOTE = (
    "POC ASSUMPTION — NOT CENELEC / RAMS / EN 50126 / FORECAST-ACCURACY STANDARD."
)


class RailForecastService:
    """Per-``traction_substation`` traction load forecast orchestration."""

    def __init__(self, db: Session) -> None:
        self._db = db
        self._datasets = RailTractionDatasetBuilder(db)

    def readiness(self, asset_id: str) -> RailForecastReadinessOut:
        resolved = self._require_traction_substation(asset_id)
        report = self._readiness_for(resolved)
        return self._readiness_out(report)

    def status(self, asset_id: str) -> RailForecastModelStatusOut:
        resolved = self._require_traction_substation(asset_id)
        report = self._readiness_for(resolved)
        readiness = self._readiness_out(report)
        path = prophet_rail_traction_load_path(resolved)
        artifact_exists = path.exists()
        artifact = None
        load_error: str | None = None
        if artifact_exists:
            artifact, load_error = self._try_load_artifact(resolved, path)

        if not readiness.sufficient_history:
            return RailForecastModelStatusOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                model_version=artifact.model_version if artifact else None,
                expected_model_version=MODEL_VERSION_RAIL_PROPHET,
                status="insufficient_history",
                artifact_exists=artifact_exists,
                artifact_path=path.name,
                inference="insufficient_history",
                train_required=False,
                readiness=readiness,
                last_training_time=_as_utc_optional(
                    artifact.trained_at if artifact else None
                ),
                training_window=_serialize_window(
                    artifact.training_window if artifact else None
                ),
                explanation=readiness.explanation,
            )

        if artifact is not None:
            return RailForecastModelStatusOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                model_version=artifact.model_version,
                expected_model_version=MODEL_VERSION_RAIL_PROPHET,
                status="ok",
                artifact_exists=True,
                artifact_path=path.name,
                inference="available",
                train_required=False,
                readiness=readiness,
                last_training_time=_as_utc_optional(artifact.trained_at),
                training_window=_serialize_window(artifact.training_window),
                explanation=None,
            )

        explanation = load_error or (
            "No valid Rail Prophet artifact on disk. "
            "Call explicit train before Prophet inference; "
            "predict may use persistence baseline fallback."
        )
        return RailForecastModelStatusOut(
            asset_id=resolved,
            zone_id=readiness.zone_id,
            model_id=MODEL_ID_PROPHET,
            model_name=MODEL_ID_PROPHET,
            model_version=None,
            expected_model_version=MODEL_VERSION_RAIL_PROPHET,
            status="train_required",
            artifact_exists=artifact_exists,
            artifact_path=path.name,
            inference="train_required",
            train_required=True,
            readiness=readiness,
            last_training_time=None,
            training_window={},
            explanation=explanation,
        )

    def status_all(self) -> RailForecastModelStatusListOut:
        asset_ids = resolve_traction_substation_asset_ids(self._db)
        return RailForecastModelStatusListOut(
            generated_at=_utcnow(),
            assets=[self.status(aid) for aid in asset_ids],
        )

    def train(
        self,
        asset_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100_000,
        horizon: timedelta | None = None,
    ) -> RailForecastTrainOut:
        """Explicit per-TRAC Prophet training. Does not run during GET forecast."""
        del horizon
        resolved = self._require_traction_substation(asset_id)
        report = self._readiness_for(resolved)
        readiness = self._readiness_out(report)

        if not readiness.sufficient_history:
            return RailForecastTrainOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                status="insufficient_history",
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                model_version=None,
                artifact_path=None,
                readiness=readiness,
                explanation=(
                    "U4.13.1 readiness failure prevents Prophet training. "
                    f"{readiness.explanation}"
                ),
            )

        panel = self._datasets.build(
            asset_id=resolved,
            start=start,
            end=end,
            limit=limit,
            resample=True,
        )
        series = prepare_traction_load_series(panel, asset_id=resolved)
        if series.empty:
            return RailForecastTrainOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                status="failed",
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                readiness=readiness,
                explanation="No valid traction load observations available for training.",
            )

        path = prophet_rail_traction_load_path(resolved)
        freq = str(report.sampling_interval or DEFAULT_FORECAST_INTERVAL)
        try:
            artifact = train_rail_traction_prophet(
                series,
                asset_id=resolved,
                readiness=report,
                require_readiness=True,
                resample_freq=freq,
                zone_id=readiness.zone_id,
                artifact_path=path,
            )
        except RailProphetInsufficientHistoryError as exc:
            return RailForecastTrainOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                status="insufficient_history",
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                readiness=readiness,
                explanation=str(exc),
            )
        except (RailProphetError, ValueError) as exc:
            return RailForecastTrainOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                status="failed",
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                readiness=readiness,
                explanation=str(exc),
            )

        meta = dict(artifact.training_metadata or {})
        return RailForecastTrainOut(
            asset_id=resolved,
            zone_id=readiness.zone_id or artifact.zone_id,
            status="trained",
            model_id=MODEL_ID_PROPHET,
            model_name=MODEL_ID_PROPHET,
            model_version=artifact.model_version,
            artifact_path=path.name,
            trained_at=_as_utc(artifact.trained_at),
            resample_freq=artifact.resample_freq,
            rows=int((artifact.training_window or {}).get("rows") or len(series)),
            training_window=_serialize_window(artifact.training_window),
            training_metadata=meta,
            validation_metrics=dict(meta.get("validation_metrics") or {}),
            validation_note=meta.get("validation_note"),
            readiness=readiness,
            explanation=None,
        )

    def forecast(
        self,
        asset_id: str,
        *,
        horizon: timedelta = DEFAULT_FORECAST_HORIZON,
        interval: str = DEFAULT_FORECAST_INTERVAL,
        limit: int = 100_000,
        recent_limit: int = 48,
    ) -> RailTractionLoadForecastOut:
        """
        Traction load forecast for one substation.

        Policy (Airport/Road parity):
        1. Insufficient history → empty points, status insufficient_history.
        2. Valid Prophet artifact → Prophet (no retrain).
        3. Else → Persistence baseline with fallback_used=True.
        """
        if horizon.total_seconds() <= 0:
            raise ValidationAppError("horizon must be positive")

        resolved = self._require_traction_substation(asset_id)
        report = self._readiness_for(resolved)
        readiness = self._readiness_out(report)
        generated = _utcnow()

        if not readiness.sufficient_history:
            return RailTractionLoadForecastOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                status="insufficient_history",
                model_available=False,
                readiness=readiness,
                forecast_horizon=None,
                forecast_interval=interval,
                generated_at=generated,
                forecast_points=[],
                recent_actual=[],
                fallback_used=False,
                explanation=(
                    "U4.13.1 readiness failure prevents forecasting. "
                    f"{readiness.explanation}"
                ),
                poc_note=_POC_NOTE,
            )

        panel = self._datasets.build(
            asset_id=resolved,
            limit=limit,
            resample=True,
        )
        series = prepare_traction_load_series(panel, asset_id=resolved)
        recent = self._recent_actual(series, limit=recent_limit)
        current = None
        current_at = None
        if len(series):
            current = float(series[TARGET_METRIC_KEY].iloc[-1])
            current_at = _as_utc(series["time"].iloc[-1].to_pydatetime())

        path = prophet_rail_traction_load_path(resolved)
        artifact, load_error = self._try_load_artifact(resolved, path)

        if artifact is not None:
            try:
                fc = predict_rail_traction_prophet(
                    artifact, horizon=horizon, interval=interval
                )
            except RailProphetError as exc:
                return self._persistence_forecast(
                    resolved=resolved,
                    readiness=readiness,
                    series=series,
                    recent=recent,
                    current=current,
                    current_at=current_at,
                    horizon=horizon,
                    interval=interval,
                    generated=generated,
                    fallback_reason=(
                        f"Prophet inference failed ({exc}); "
                        "persistence baseline used."
                    ),
                    training_window=_serialize_window(artifact.training_window),
                )

            if fc.status != "ok" or not fc.points:
                return self._persistence_forecast(
                    resolved=resolved,
                    readiness=readiness,
                    series=series,
                    recent=recent,
                    current=current,
                    current_at=current_at,
                    horizon=horizon,
                    interval=interval,
                    generated=generated,
                    fallback_reason=(
                        fc.explanation
                        or "Prophet produced no usable points; "
                        "persistence baseline used."
                    ),
                    training_window=_serialize_window(artifact.training_window),
                )

            points = [
                RailForecastPointOut(
                    timestamp=_as_utc(p.timestamp),
                    horizon=p.horizon,
                    predicted_traction_load_pct=float(p.predicted_traction_load_pct),
                    predicted_lower=(
                        float(p.predicted_lower)
                        if p.predicted_lower is not None
                        else None
                    ),
                    predicted_upper=(
                        float(p.predicted_upper)
                        if p.predicted_upper is not None
                        else None
                    ),
                )
                for p in fc.points
            ]
            return RailTractionLoadForecastOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                model_id=MODEL_ID_PROPHET,
                model_name=MODEL_ID_PROPHET,
                model_version=artifact.model_version,
                status="ok",
                model_available=True,
                readiness=readiness,
                forecast_horizon=fc.forecast_horizon,
                forecast_interval=fc.forecast_interval or interval,
                current_traction_load_pct=current,
                current_traction_load_at=current_at,
                origin_time=_as_utc_optional(fc.origin_time),
                generated_at=generated,
                forecast_points=points,
                recent_actual=recent,
                confidence=RailForecastConfidenceOut(
                    interval_width=0.80,
                    level="poc",
                    note=(
                        "POC Rail Prophet traction load forecast; "
                        "not CENELEC / railway forecast-accuracy certified."
                    ),
                ),
                fallback_used=False,
                fallback_reason=None,
                training_window=_serialize_window(artifact.training_window),
                explanation=None,
                poc_note=_POC_NOTE,
            )

        reason = load_error or (
            "Prophet artifact unavailable; persistence baseline used."
        )
        return self._persistence_forecast(
            resolved=resolved,
            readiness=readiness,
            series=series,
            recent=recent,
            current=current,
            current_at=current_at,
            horizon=horizon,
            interval=interval,
            generated=generated,
            fallback_reason=reason,
            training_window={},
        )

    def _require_traction_substation(self, asset_id: str) -> str:
        aid = str(asset_id or "").strip()
        if not aid:
            raise ValidationAppError("asset_id is required")
        resolved = resolve_traction_substation_asset_ids(self._db, asset_id=aid)
        if not resolved:
            raise NotFoundError(f"Rail traction substation not found: {aid}")
        return resolved[0]

    def _readiness_for(self, asset_id: str) -> RailTractionDataReadiness:
        reports = self._datasets.readiness_report(asset_id=asset_id)
        if not reports:
            return RailTractionDataReadiness(
                asset_id=asset_id,
                zone_id=None,
                first_observed_at=None,
                last_observed_at=None,
                raw_reading_count=0,
                resampled_observation_count=0,
                missing_data_pct=100.0,
                sampling_interval=DEFAULT_FORECAST_INTERVAL,
                sufficient_history=False,
                observed_span_seconds=0.0,
                readiness_threshold_seconds=float(
                    MIN_SPAN_FOR_POC_READY.total_seconds()
                ),
                explanation="No readiness report available for asset.",
            )
        return reports[0]

    def _try_load_artifact(
        self, asset_id: str, path: Path
    ) -> tuple[Any | None, str | None]:
        if not path.exists():
            return None, f"Rail Prophet artifact not found: {path.name}"
        try:
            artifact = load_rail_traction_prophet_artifact(
                path, expected_asset_id=asset_id
            )
            return artifact, None
        except RailProphetArtifactError as exc:
            return None, str(exc)
        except Exception as exc:  # noqa: BLE001
            return None, f"Failed to load Rail Prophet artifact: {exc}"

    def _persistence_forecast(
        self,
        *,
        resolved: str,
        readiness: RailForecastReadinessOut,
        series: pd.DataFrame,
        recent: list[RailActualTractionLoadPointOut],
        current: float | None,
        current_at: datetime | None,
        horizon: timedelta,
        interval: str,
        generated: datetime,
        fallback_reason: str,
        training_window: dict[str, Any],
    ) -> RailTractionLoadForecastOut:
        fc = forecast_persistence(
            series,
            asset_id=resolved,
            horizon=horizon,
            interval=interval,
        )
        if fc.status != "ok" or not fc.points:
            return RailTractionLoadForecastOut(
                asset_id=resolved,
                zone_id=readiness.zone_id,
                model_id=MODEL_ID_PERSISTENCE,
                model_name=MODEL_ID_PERSISTENCE,
                model_version=None,
                status="model_unavailable",
                model_available=False,
                readiness=readiness,
                forecast_horizon=fc.forecast_horizon,
                forecast_interval=interval,
                current_traction_load_pct=current,
                current_traction_load_at=current_at,
                origin_time=_as_utc_optional(fc.origin_time),
                generated_at=generated,
                forecast_points=[],
                recent_actual=recent,
                fallback_used=True,
                fallback_reason=fallback_reason,
                training_window=training_window,
                explanation=(
                    fc.explanation
                    or "Persistence baseline could not produce forecast points."
                ),
                poc_note=_POC_NOTE,
            )

        points = [
            RailForecastPointOut(
                timestamp=_as_utc(p.timestamp),
                horizon=p.horizon,
                predicted_traction_load_pct=float(p.predicted_traction_load_pct),
                predicted_lower=None,
                predicted_upper=None,
            )
            for p in fc.points
        ]
        return RailTractionLoadForecastOut(
            asset_id=resolved,
            zone_id=readiness.zone_id,
            model_id=MODEL_ID_PERSISTENCE,
            model_name=MODEL_ID_PERSISTENCE,
            model_version=None,
            status="ok",
            model_available=True,
            readiness=readiness,
            forecast_horizon=fc.forecast_horizon,
            forecast_interval=fc.forecast_interval or interval,
            current_traction_load_pct=current,
            current_traction_load_at=current_at,
            origin_time=_as_utc_optional(fc.origin_time),
            generated_at=generated,
            forecast_points=points,
            recent_actual=recent,
            confidence=RailForecastConfidenceOut(
                interval_width=0.0,
                level="poc",
                note=(
                    "Persistence baseline fallback — not a Prophet forecast; "
                    "POC only."
                ),
            ),
            fallback_used=True,
            fallback_reason=fallback_reason,
            training_window=training_window,
            explanation=None,
            poc_note=_POC_NOTE,
        )

    @staticmethod
    def _readiness_out(report: RailTractionDataReadiness) -> RailForecastReadinessOut:
        status = "ok" if report.sufficient_history else "insufficient_history"
        return RailForecastReadinessOut(
            asset_id=report.asset_id,
            zone_id=report.zone_id,
            utility_kind=RAIL_UTILITY_KIND,
            asset_type=TRACTION_SUBSTATION_ASSET_TYPE,
            target_metric=TARGET_METRIC_KEY,
            sufficient_history=bool(report.sufficient_history),
            status=status,
            raw_reading_count=int(report.raw_reading_count),
            resampled_observation_count=int(report.resampled_observation_count),
            observed_span_seconds=float(report.observed_span_seconds),
            readiness_threshold_seconds=float(report.readiness_threshold_seconds),
            sampling_interval=report.sampling_interval,
            missing_data_pct=float(report.missing_data_pct),
            first_observed_at=_as_utc_optional(report.first_observed_at),
            last_observed_at=_as_utc_optional(report.last_observed_at),
            explanation=report.explanation,
        )

    @staticmethod
    def _recent_actual(
        series: pd.DataFrame, *, limit: int = 48
    ) -> list[RailActualTractionLoadPointOut]:
        if series is None or series.empty:
            return []
        tail = series.tail(limit)
        out: list[RailActualTractionLoadPointOut] = []
        for _, row in tail.iterrows():
            out.append(
                RailActualTractionLoadPointOut(
                    timestamp=_as_utc(pd.Timestamp(row["time"]).to_pydatetime()),
                    traction_load_pct=float(row[TARGET_METRIC_KEY]),
                )
            )
        return out


def _serialize_window(window: dict[str, Any] | None) -> dict[str, Any]:
    if not window:
        return {}
    out: dict[str, Any] = dict(window)
    for key in ("start", "end"):
        value = out.get(key)
        if isinstance(value, datetime):
            out[key] = _as_utc(value).isoformat()
        elif hasattr(value, "isoformat"):
            ts = pd.Timestamp(value)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            out[key] = ts.isoformat()
    return out


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _as_utc_optional(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return _as_utc(value)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["RailForecastService"]
