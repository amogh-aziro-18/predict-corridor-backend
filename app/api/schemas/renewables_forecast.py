"""Renewables generation forecast API schemas (Phase U2.13.2).

Asset-scoped contracts for per-``solar_array`` / ``wind_turbine`` active_power_kw
forecasting. Does not represent corridor-aggregated predictions.
INV / inverter_station assets are out of forecast scope.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.ml.renewables.constants import ACTIVE_POWER_KW_HIGH, ACTIVE_POWER_KW_LOW

RenewablesForecastStatusLiteral = Literal[
    "ok",
    "insufficient_history",
    "train_required",
    "model_unavailable",
]

RenewablesForecastTrainStatusLiteral = Literal[
    "trained",
    "insufficient_history",
    "failed",
]


class RenewablesForecastPointOut(BaseModel):
    """Single future active_power_kw prediction point."""

    timestamp: datetime = Field(description="UTC-aware forecast timestamp.")
    horizon: str = Field(
        description="Horizon label relative to origin (e.g. '1min', '5min', '1h')."
    )
    predicted_active_power_kw: float = Field(
        ge=ACTIVE_POWER_KW_LOW,
        le=ACTIVE_POWER_KW_HIGH,
        description=(
            f"Predicted active_power_kw in [{ACTIVE_POWER_KW_LOW}, "
            f"{ACTIVE_POWER_KW_HIGH}] (POC clamp)."
        ),
    )
    predicted_lower: float | None = Field(
        default=None,
        ge=ACTIVE_POWER_KW_LOW,
        le=ACTIVE_POWER_KW_HIGH,
        description="Optional lower prediction interval bound (POC clamp).",
    )
    predicted_upper: float | None = Field(
        default=None,
        ge=ACTIVE_POWER_KW_LOW,
        le=ACTIVE_POWER_KW_HIGH,
        description="Optional upper prediction interval bound (POC clamp).",
    )

    @model_validator(mode="after")
    def _validate_interval_order(self) -> RenewablesForecastPointOut:
        yhat = self.predicted_active_power_kw
        ylow = self.predicted_lower
        yup = self.predicted_upper
        if ylow is not None and ylow > yhat:
            raise ValueError(
                "predicted_lower must not exceed predicted_active_power_kw"
            )
        if yup is not None and yup < yhat:
            raise ValueError(
                "predicted_upper must not be below predicted_active_power_kw"
            )
        if ylow is not None and yup is not None and ylow > yup:
            raise ValueError("predicted_lower must not exceed predicted_upper")
        return self


class RenewablesActualActivePowerPointOut(BaseModel):
    """Observed active_power_kw from telemetry (not fabricated)."""

    timestamp: datetime = Field(description="UTC-aware observation timestamp.")
    active_power_kw: float = Field(
        ge=ACTIVE_POWER_KW_LOW,
        le=ACTIVE_POWER_KW_HIGH,
        description="Observed active_power_kw (POC clamp domain).",
    )


class RenewablesForecastConfidenceOut(BaseModel):
    """POC confidence metadata for Renewables generation forecasts."""

    interval_width: float = Field(default=0.80, ge=0.0, le=1.0)
    level: str = Field(
        default="poc",
        description="Confidence level label (e.g. poc, limited).",
    )
    note: str | None = Field(
        default=(
            "POC Renewables active_power_kw forecast — not plant-metering / "
            "forecast-accuracy certified."
        )
    )


class RenewablesForecastReadinessOut(BaseModel):
    """U2.13.1 data-readiness summary for one solar_array / wind_turbine."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="renewables")
    asset_type: str | None = Field(
        default=None,
        description="solar_array | wind_turbine when known.",
    )
    target_metric: str = Field(default="active_power_kw")
    sufficient_history: bool
    status: RenewablesForecastStatusLiteral = Field(
        description=(
            "ok when sufficient_history is true; otherwise insufficient_history."
        )
    )
    raw_reading_count: int = Field(ge=0, default=0)
    resampled_observation_count: int = Field(
        ge=0,
        default=0,
        description="Historical observation count after resampling.",
    )
    observed_span_seconds: float = Field(ge=0.0, default=0.0)
    readiness_threshold_seconds: float = Field(ge=0.0, default=0.0)
    sampling_interval: str | None = None
    missing_data_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    first_observed_at: datetime | None = None
    last_observed_at: datetime | None = None
    explanation: str = Field(
        description="Human-readable readiness explanation.",
    )


class RenewablesForecastModelStatusOut(BaseModel):
    """Per-generation model/artifact readiness for Renewables forecasting."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="renewables")
    asset_type: str | None = None
    assessment_kind: str = Field(default="active_power_forecast_model")
    target_metric: str = Field(default="active_power_kw")
    model_id: str = Field(
        description="Model identity (prophet | persistence)."
    )
    model_name: str | None = Field(
        default=None,
        description="Optional display name; defaults to model_id when omitted by clients.",
    )
    model_version: str | None = None
    expected_model_version: str | None = None
    status: RenewablesForecastStatusLiteral
    artifact_exists: bool
    artifact_path: str | None = None
    inference: str = Field(
        description=(
            "available | train_required | baseline_fallback | unavailable | "
            "insufficient_history"
        )
    )
    train_required: bool = Field(
        description="True when explicit Prophet training is required for this asset."
    )
    readiness: RenewablesForecastReadinessOut | None = None
    last_training_time: datetime | None = None
    training_window: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None


class RenewablesForecastTrainOut(BaseModel):
    """Explicit per-generation Prophet training response."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="renewables")
    asset_type: str | None = None
    assessment_kind: str = Field(default="active_power_forecast_model")
    target_metric: str = Field(default="active_power_kw")
    status: RenewablesForecastTrainStatusLiteral
    model_id: str = Field(default="prophet")
    model_name: str = Field(default="prophet")
    model_version: str | None = None
    artifact_path: str | None = None
    trained_at: datetime | None = None
    resample_freq: str | None = None
    rows: int | None = Field(default=None, ge=0)
    training_window: dict[str, Any] = Field(default_factory=dict)
    training_metadata: dict[str, Any] = Field(default_factory=dict)
    validation_metrics: dict[str, Any] = Field(default_factory=dict)
    validation_note: str | None = None
    readiness: RenewablesForecastReadinessOut | None = None
    explanation: str | None = Field(
        default=None,
        description="Failure or readiness detail when training did not succeed.",
    )


class RenewablesActivePowerForecastOut(BaseModel):
    """
    Asset-scoped active_power_kw forecast response.

    ``model_id`` distinguishes Prophet from Persistence.
    A baseline fallback must never set ``model_id`` to ``prophet``.
    When ``status`` is ``insufficient_history``, ``forecast_points`` must be empty.
    """

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="renewables")
    asset_type: str | None = None
    assessment_kind: str = Field(default="active_power_forecast_model")
    target_metric: str = Field(default="active_power_kw")
    unit: str = Field(default="kW")
    model_id: str = Field(
        description="prophet | persistence — never mislabel baselines."
    )
    model_name: str | None = None
    model_version: str | None = None
    status: RenewablesForecastStatusLiteral
    model_available: bool = Field(
        default=False,
        description="True when a forecast model produced usable points.",
    )
    readiness: RenewablesForecastReadinessOut | None = None
    forecast_horizon: str | None = None
    forecast_interval: str | None = Field(
        default=None,
        description="Forecast step interval (e.g. '1min').",
    )
    current_active_power_kw: float | None = Field(
        default=None,
        ge=ACTIVE_POWER_KW_LOW,
        le=ACTIVE_POWER_KW_HIGH,
        description="Latest observed active_power_kw when available.",
    )
    current_active_power_at: datetime | None = None
    origin_time: datetime | None = Field(
        default=None,
        description="Forecast origin (last history timestamp) when available.",
    )
    generated_at: datetime
    forecast_points: list[RenewablesForecastPointOut] = Field(default_factory=list)
    recent_actual: list[RenewablesActualActivePowerPointOut] = Field(
        default_factory=list
    )
    confidence: RenewablesForecastConfidenceOut = Field(
        default_factory=RenewablesForecastConfidenceOut
    )
    fallback_used: bool = Field(
        default=False,
        description="True when Persistence was returned because Prophet was unavailable.",
    )
    fallback_reason: str | None = None
    training_window: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None
    poc_note: str = Field(
        default=(
            "POC ASSUMPTION — NOT PLANT-METERING / FORECAST-ACCURACY STANDARD."
        )
    )

    @model_validator(mode="after")
    def _validate_status_points_contract(self) -> RenewablesActivePowerForecastOut:
        if self.status == "insufficient_history" and self.forecast_points:
            raise ValueError(
                "insufficient_history responses must not include forecast_points"
            )
        if self.model_id == "prophet" and self.fallback_used:
            raise ValueError(
                "Prophet responses must not set fallback_used=True "
                "(baselines must not be labelled as Prophet)"
            )
        if self.status == "ok" and self.model_available and not self.forecast_points:
            raise ValueError(
                "ok + model_available responses must include at least one forecast point"
            )
        return self


class RenewablesForecastModelStatusListOut(BaseModel):
    """Corridor summary of per-generation Renewables forecast model statuses."""

    utility_kind: str = Field(default="renewables")
    target_metric: str = Field(default="active_power_kw")
    generated_at: datetime
    assets: list[RenewablesForecastModelStatusOut] = Field(default_factory=list)


__all__ = [
    "RenewablesActivePowerForecastOut",
    "RenewablesActualActivePowerPointOut",
    "RenewablesForecastConfidenceOut",
    "RenewablesForecastModelStatusListOut",
    "RenewablesForecastModelStatusOut",
    "RenewablesForecastPointOut",
    "RenewablesForecastReadinessOut",
    "RenewablesForecastStatusLiteral",
    "RenewablesForecastTrainOut",
    "RenewablesForecastTrainStatusLiteral",
]
