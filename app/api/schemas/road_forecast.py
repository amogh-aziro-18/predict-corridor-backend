"""Road congestion forecast API schemas (Phase R5.5.1).

Asset-scoped contracts for per-``road_segment`` congestion forecasting.
Does not represent corridor-aggregated predictions.
Does not implement service/router behaviour — schemas only.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Semantic forecast / model status values for Road API responses.
RoadForecastStatusLiteral = Literal[
    "ok",
    "insufficient_history",
    "train_required",
    "model_unavailable",
]

# Training outcome statuses (train endpoint).
RoadForecastTrainStatusLiteral = Literal[
    "trained",
    "insufficient_history",
    "failed",
]


class RoadForecastPointOut(BaseModel):
    """Single future congestion prediction point."""

    timestamp: datetime = Field(description="UTC-aware forecast timestamp.")
    horizon: str = Field(
        description="Horizon label relative to origin (e.g. '1min', '5min', '1h')."
    )
    predicted_congestion: float = Field(
        ge=0.0,
        le=1.0,
        description="Predicted congestion_index in [0, 1].",
    )
    predicted_lower: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional lower prediction interval bound in [0, 1].",
    )
    predicted_upper: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional upper prediction interval bound in [0, 1].",
    )

    @model_validator(mode="after")
    def _validate_interval_order(self) -> RoadForecastPointOut:
        yhat = self.predicted_congestion
        ylow = self.predicted_lower
        yup = self.predicted_upper
        if ylow is not None and ylow > yhat:
            raise ValueError(
                "predicted_lower must not exceed predicted_congestion"
            )
        if yup is not None and yup < yhat:
            raise ValueError(
                "predicted_upper must not be below predicted_congestion"
            )
        if ylow is not None and yup is not None and ylow > yup:
            raise ValueError("predicted_lower must not exceed predicted_upper")
        return self


class RoadActualCongestionPointOut(BaseModel):
    """Observed congestion from telemetry (not fabricated)."""

    timestamp: datetime = Field(description="UTC-aware observation timestamp.")
    congestion_index: float = Field(
        ge=0.0,
        le=1.0,
        description="Observed congestion_index in [0, 1].",
    )


class RoadForecastConfidenceOut(BaseModel):
    """POC confidence metadata for Road congestion forecasts."""

    interval_width: float = Field(default=0.80, ge=0.0, le=1.0)
    level: str = Field(
        default="poc",
        description="Confidence level label (e.g. poc, limited).",
    )
    note: str | None = Field(
        default=(
            "POC Road congestion forecast — not traffic-engineering / "
            "forecast-accuracy certified."
        )
    )


class RoadForecastReadinessOut(BaseModel):
    """
    R5.1 data-readiness summary for one road_segment.

    Maps service-facing fields from ``RoadAssetDataReadiness``.
    """

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="road")
    asset_type: str = Field(default="road_segment")
    target_metric: str = Field(default="congestion_index")
    sufficient_history: bool
    status: RoadForecastStatusLiteral = Field(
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


class RoadForecastModelStatusOut(BaseModel):
    """Per-segment model/artifact readiness for Road congestion forecasting."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="road")
    asset_type: str = Field(default="road_segment")
    assessment_kind: str = Field(default="congestion_forecast_model")
    target_metric: str = Field(default="congestion_index")
    model_id: str = Field(
        description="Model identity (prophet | persistence | moving_average)."
    )
    model_name: str | None = Field(
        default=None,
        description="Optional display name; defaults to model_id when omitted by clients.",
    )
    model_version: str | None = None
    expected_model_version: str | None = None
    status: RoadForecastStatusLiteral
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
    readiness: RoadForecastReadinessOut | None = None
    last_training_time: datetime | None = None
    training_window: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None


class RoadForecastTrainOut(BaseModel):
    """Explicit per-segment Prophet training response."""

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="road")
    asset_type: str = Field(default="road_segment")
    assessment_kind: str = Field(default="congestion_forecast_model")
    target_metric: str = Field(default="congestion_index")
    status: RoadForecastTrainStatusLiteral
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
    readiness: RoadForecastReadinessOut | None = None
    explanation: str | None = Field(
        default=None,
        description="Failure or readiness detail when training did not succeed.",
    )


class RoadCongestionForecastOut(BaseModel):
    """
    Asset-scoped congestion forecast response.

    ``model_id`` distinguishes Prophet from Persistence / Moving Average.
    A baseline fallback must never set ``model_id`` to ``prophet``.
    When ``status`` is ``insufficient_history``, ``forecast_points`` must be empty.
    """

    asset_id: str
    zone_id: str | None = None
    utility_kind: str = Field(default="road")
    asset_type: str = Field(default="road_segment")
    assessment_kind: str = Field(default="congestion_forecast_model")
    target_metric: str = Field(default="congestion_index")
    unit: str = Field(default="0-1")
    model_id: str = Field(
        description="prophet | persistence | moving_average — never mislabel baselines."
    )
    model_name: str | None = None
    model_version: str | None = None
    status: RoadForecastStatusLiteral
    model_available: bool = Field(
        default=False,
        description="True when a forecast model produced usable points.",
    )
    readiness: RoadForecastReadinessOut | None = None
    forecast_horizon: str | None = None
    forecast_interval: str | None = Field(
        default=None,
        description="Forecast step interval (e.g. '1min').",
    )
    current_congestion: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Latest observed congestion_index when available.",
    )
    current_congestion_at: datetime | None = None
    origin_time: datetime | None = Field(
        default=None,
        description="Forecast origin (last history timestamp) when available.",
    )
    generated_at: datetime
    forecast_points: list[RoadForecastPointOut] = Field(default_factory=list)
    recent_actual: list[RoadActualCongestionPointOut] = Field(default_factory=list)
    confidence: RoadForecastConfidenceOut = Field(
        default_factory=RoadForecastConfidenceOut
    )
    fallback_used: bool = Field(
        default=False,
        description="True when Persistence (or MA) was returned because Prophet was unavailable.",
    )
    fallback_reason: str | None = None
    training_window: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None
    poc_note: str = Field(
        default=(
            "POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / FORECAST-ACCURACY STANDARD."
        )
    )

    @model_validator(mode="after")
    def _validate_status_points_contract(self) -> RoadCongestionForecastOut:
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


class RoadForecastModelStatusListOut(BaseModel):
    """Corridor summary of per-segment Road forecast model statuses."""

    utility_kind: str = Field(default="road")
    target_metric: str = Field(default="congestion_index")
    generated_at: datetime
    assets: list[RoadForecastModelStatusOut] = Field(default_factory=list)


__all__ = [
    "RoadActualCongestionPointOut",
    "RoadCongestionForecastOut",
    "RoadForecastConfidenceOut",
    "RoadForecastModelStatusListOut",
    "RoadForecastModelStatusOut",
    "RoadForecastPointOut",
    "RoadForecastReadinessOut",
    "RoadForecastStatusLiteral",
    "RoadForecastTrainOut",
    "RoadForecastTrainStatusLiteral",
]
