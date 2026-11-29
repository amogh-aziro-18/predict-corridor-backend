"""Airport terminal HVAC load forecast API schemas (Phase U3.13.2).

Asset-scoped contracts for per-``terminal_hvac`` HVAC load forecasting.
Does not represent corridor-aggregated predictions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

AirportForecastStatusLiteral = Literal[
    "ok",
    "insufficient_history",
    "train_required",
    "model_unavailable",
]

AirportForecastTrainStatusLiteral = Literal[
    "trained",
    "insufficient_history",
    "failed",
]


class AirportForecastPointOut(BaseModel):
    """Single future HVAC load prediction point."""

    timestamp: datetime = Field(description="UTC-aware forecast timestamp.")
    horizon: str = Field(
        description="Horizon label relative to origin (e.g. '1min', '5min', '1h')."
    )
    predicted_hvac_load_pct: float = Field(
        ge=0.0,
        le=100.0,
        description="Predicted hvac_load_pct in [0, 100].",
    )
    predicted_lower: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional lower prediction interval bound in [0, 100].",
    )
    predicted_upper: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional upper prediction interval bound in [0, 100].",
    )

    @model_validator(mode="after")
    def _validate_interval_order(self) -> AirportForecastPointOut:
        yhat = self.predicted_hvac_load_pct
        ylow = self.predicted_lower
        yup = self.predicted_upper
        if ylow is not None and ylow > yhat:
            raise ValueError(
                "predicted_lower must not exceed predicted_hvac_load_pct"
            )
        if yup is not None and yup < yhat:
            raise ValueError(
                "predicted_upper must not be below predicted_hvac_load_pct"
            )
        if ylow is not None and yup is not None and ylow > yup:
            raise ValueError("predicted_lower must not exceed predicted_upper")
        return self


class AirportActualHvacLoadPointOut(BaseModel):
    """Observed HVAC load from telemetry (not fabricated)."""

    timestamp: datetime = Field(description="UTC-aware observation timestamp.")
    hvac_load_pct: float = Field(
        ge=0.0,
        le=100.0,
        description="Observed hvac_load_pct in [0, 100].",
    )


class AirportForecastConfidenceOut(BaseModel):
    """POC confidence metadata for Buildings HVAC load forecasts."""

    interval_width: float = Field(default=0.80, ge=0.0, le=1.0)
    level: str = Field(
        default="poc",
        description="Confidence level label (e.g. poc, limited).",
    )
    note: str | None = Field(
        default=(
            "POC Airport HVAC load forecast — not airside / ICAO / "
            "forecast-accuracy certified."
        )
    )


class AirportForecastReadinessOut(BaseModel):
    """U3.13.1 data-readiness summary for one terminal_hvac."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="airport")
    asset_type: str = Field(default="terminal_hvac")
    target_metric: str = Field(default="hvac_load_pct")
    sufficient_history: bool
    status: AirportForecastStatusLiteral = Field(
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


class AirportForecastModelStatusOut(BaseModel):
    """Per-TRM model/artifact readiness for Airport HVAC load forecasting."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="airport")
    asset_type: str = Field(default="terminal_hvac")
    assessment_kind: str = Field(default="hvac_load_forecast_model")
    target_metric: str = Field(default="hvac_load_pct")
    model_id: str = Field(
        description="Model identity (prophet | persistence)."
    )
    model_name: str | None = Field(
        default=None,
        description="Optional display name; defaults to model_id when omitted by clients.",
    )
    model_version: str | None = None
    expected_model_version: str | None = None
    status: AirportForecastStatusLiteral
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
    readiness: AirportForecastReadinessOut | None = None
    last_training_time: datetime | None = None
    training_window: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None


class AirportForecastTrainOut(BaseModel):
    """Explicit per-TRM Prophet training response."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="airport")
    asset_type: str = Field(default="terminal_hvac")
    assessment_kind: str = Field(default="hvac_load_forecast_model")
    target_metric: str = Field(default="hvac_load_pct")
    status: AirportForecastTrainStatusLiteral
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
    readiness: AirportForecastReadinessOut | None = None
    explanation: str | None = Field(
        default=None,
        description="Failure or readiness detail when training did not succeed.",
    )


class AirportHvacLoadForecastOut(BaseModel):
    """
    Asset-scoped HVAC load forecast response.

    ``model_id`` distinguishes Prophet from Persistence.
    A baseline fallback must never set ``model_id`` to ``prophet``.
    When ``status`` is ``insufficient_history``, ``forecast_points`` must be empty.
    """

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="airport")
    asset_type: str = Field(default="terminal_hvac")
    assessment_kind: str = Field(default="hvac_load_forecast_model")
    target_metric: str = Field(default="hvac_load_pct")
    unit: str = Field(default="%")
    model_id: str = Field(
        description="prophet | persistence — never mislabel baselines."
    )
    model_name: str | None = None
    model_version: str | None = None
    status: AirportForecastStatusLiteral
    model_available: bool = Field(
        default=False,
        description="True when a forecast model produced usable points.",
    )
    readiness: AirportForecastReadinessOut | None = None
    forecast_horizon: str | None = None
    forecast_interval: str | None = Field(
        default=None,
        description="Forecast step interval (e.g. '1min').",
    )
    current_hvac_load_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Latest observed hvac_load_pct when available.",
    )
    current_hvac_load_at: datetime | None = None
    origin_time: datetime | None = Field(
        default=None,
        description="Forecast origin (last history timestamp) when available.",
    )
    generated_at: datetime
    forecast_points: list[AirportForecastPointOut] = Field(default_factory=list)
    recent_actual: list[AirportActualHvacLoadPointOut] = Field(default_factory=list)
    confidence: AirportForecastConfidenceOut = Field(
        default_factory=AirportForecastConfidenceOut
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
            "POC ASSUMPTION — NOT AIRSIDE / ICAO / FORECAST-ACCURACY STANDARD."
        )
    )

    @model_validator(mode="after")
    def _validate_status_points_contract(self) -> AirportHvacLoadForecastOut:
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


class AirportForecastModelStatusListOut(BaseModel):
    """Corridor summary of per-TRM Airport forecast model statuses."""

    utility_kind: str = Field(default="airport")
    target_metric: str = Field(default="hvac_load_pct")
    generated_at: datetime
    assets: list[AirportForecastModelStatusOut] = Field(default_factory=list)


__all__ = [
    "AirportActualHvacLoadPointOut",
    "AirportForecastConfidenceOut",
    "AirportForecastModelStatusListOut",
    "AirportForecastModelStatusOut",
    "AirportForecastPointOut",
    "AirportForecastReadinessOut",
    "AirportForecastStatusLiteral",
    "AirportForecastTrainOut",
    "AirportForecastTrainStatusLiteral",
    "AirportHvacLoadForecastOut",
]
