"""Phase R5.5.1 — Road congestion forecast API schema contracts."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.api.schemas.road_forecast import (
    RoadActualCongestionPointOut,
    RoadCongestionForecastOut,
    RoadForecastConfidenceOut,
    RoadForecastModelStatusOut,
    RoadForecastPointOut,
    RoadForecastReadinessOut,
    RoadForecastTrainOut,
)


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready(*, sufficient: bool = True) -> RoadForecastReadinessOut:
    return RoadForecastReadinessOut(
        asset_id="RD-A-01",
        zone_id="zone-a",
        sufficient_history=sufficient,
        status="ok" if sufficient else "insufficient_history",
        raw_reading_count=1000 if sufficient else 20,
        resampled_observation_count=180 if sufficient else 6,
        observed_span_seconds=10800.0 if sufficient else 8800.0,
        readiness_threshold_seconds=7200.0,
        sampling_interval="1min",
        missing_data_pct=2.0,
        first_observed_at=_ts(0),
        last_observed_at=_ts(30),
        explanation="fixture ready" if sufficient else "only 6 resampled points",
    )


def test_valid_readiness_response() -> None:
    readiness = _ready(sufficient=True)
    assert readiness.utility_kind == "road"
    assert readiness.asset_type == "road_segment"
    assert readiness.target_metric == "congestion_index"
    assert readiness.sufficient_history is True
    assert readiness.status == "ok"
    assert readiness.resampled_observation_count == 180


def test_valid_prophet_forecast_response() -> None:
    point = RoadForecastPointOut(
        timestamp=_ts(1),
        horizon="1min",
        predicted_congestion=0.42,
        predicted_lower=0.30,
        predicted_upper=0.55,
    )
    payload = RoadCongestionForecastOut(
        asset_id="RD-A-01",
        zone_id="zone-a",
        model_id="prophet",
        model_name="prophet",
        model_version="road_congestion_prophet_v1",
        status="ok",
        model_available=True,
        readiness=_ready(),
        forecast_horizon="1h @ 1min",
        forecast_interval="1min",
        current_congestion=0.40,
        current_congestion_at=_ts(0),
        origin_time=_ts(0),
        generated_at=_ts(0),
        forecast_points=[point],
        recent_actual=[
            RoadActualCongestionPointOut(timestamp=_ts(0), congestion_index=0.40)
        ],
        confidence=RoadForecastConfidenceOut(),
        fallback_used=False,
    )
    assert payload.model_id == "prophet"
    assert payload.utility_kind == "road"
    assert payload.target_metric == "congestion_index"
    assert len(payload.forecast_points) == 1
    assert payload.forecast_points[0].predicted_lower == pytest.approx(0.30)


def test_valid_persistence_fallback_response() -> None:
    payload = RoadCongestionForecastOut(
        asset_id="RD-B-01",
        zone_id="zone-b",
        model_id="persistence",
        model_name="persistence",
        model_version=None,
        status="ok",
        model_available=True,
        readiness=_ready(),
        forecast_horizon="1h @ 1min",
        forecast_interval="1min",
        current_congestion=0.55,
        current_congestion_at=_ts(0),
        generated_at=_ts(0),
        forecast_points=[
            RoadForecastPointOut(
                timestamp=_ts(1),
                horizon="1min",
                predicted_congestion=0.55,
            )
        ],
        fallback_used=True,
        fallback_reason="Prophet artifact unavailable; persistence baseline used.",
    )
    assert payload.model_id == "persistence"
    assert payload.fallback_used is True
    assert payload.model_id != "prophet"


def test_insufficient_history_has_no_forecast_points() -> None:
    payload = RoadCongestionForecastOut(
        asset_id="RD-C-01",
        model_id="prophet",
        status="insufficient_history",
        model_available=False,
        readiness=_ready(sufficient=False),
        generated_at=_ts(0),
        forecast_points=[],
        explanation="R5.1 readiness failure",
    )
    assert payload.forecast_points == []
    assert payload.status == "insufficient_history"


def test_insufficient_history_rejects_nonempty_points() -> None:
    with pytest.raises(ValidationError, match="insufficient_history"):
        RoadCongestionForecastOut(
            asset_id="RD-C-01",
            model_id="prophet",
            status="insufficient_history",
            model_available=False,
            generated_at=_ts(0),
            forecast_points=[
                RoadForecastPointOut(
                    timestamp=_ts(1),
                    horizon="1min",
                    predicted_congestion=0.2,
                )
            ],
        )


def test_invalid_congestion_values_rejected() -> None:
    with pytest.raises(ValidationError):
        RoadForecastPointOut(
            timestamp=_ts(1),
            horizon="1min",
            predicted_congestion=1.5,
        )
    with pytest.raises(ValidationError):
        RoadForecastPointOut(
            timestamp=_ts(1),
            horizon="1min",
            predicted_congestion=-0.1,
        )
    with pytest.raises(ValidationError):
        RoadActualCongestionPointOut(timestamp=_ts(0), congestion_index=2.0)


def test_invalid_prediction_interval_ordering() -> None:
    with pytest.raises(ValidationError, match="predicted_lower"):
        RoadForecastPointOut(
            timestamp=_ts(1),
            horizon="1min",
            predicted_congestion=0.40,
            predicted_lower=0.50,
            predicted_upper=0.60,
        )
    with pytest.raises(ValidationError, match="predicted_upper"):
        RoadForecastPointOut(
            timestamp=_ts(1),
            horizon="1min",
            predicted_congestion=0.40,
            predicted_lower=0.20,
            predicted_upper=0.30,
        )


def test_timestamp_utc_aware_accepted() -> None:
    point = RoadForecastPointOut(
        timestamp=_ts(5),
        horizon="5min",
        predicted_congestion=0.33,
    )
    assert point.timestamp.tzinfo is not None
    assert point.timestamp.utcoffset() is not None


def test_explicit_model_identity_and_no_prophet_fallback_mislabel() -> None:
    with pytest.raises(ValidationError, match="fallback_used"):
        RoadCongestionForecastOut(
            asset_id="RD-A-01",
            model_id="prophet",
            status="ok",
            model_available=True,
            generated_at=_ts(0),
            forecast_points=[
                RoadForecastPointOut(
                    timestamp=_ts(1),
                    horizon="1min",
                    predicted_congestion=0.2,
                )
            ],
            fallback_used=True,
            fallback_reason="should not label as prophet",
        )


def test_model_status_train_required() -> None:
    status = RoadForecastModelStatusOut(
        asset_id="RD-D-01",
        zone_id="zone-d",
        model_id="prophet",
        model_version=None,
        status="train_required",
        artifact_exists=False,
        artifact_path="prophet_road_congestion_RD-D-01.pkl",
        inference="train_required",
        train_required=True,
        readiness=_ready(),
        explanation="No Prophet artifact on disk.",
    )
    assert status.train_required is True
    assert status.status == "train_required"
    assert status.target_metric == "congestion_index"


def test_train_response_success_and_failure_shapes() -> None:
    ok = RoadForecastTrainOut(
        asset_id="RD-A-01",
        status="trained",
        model_id="prophet",
        model_version="road_congestion_prophet_v1",
        artifact_path="prophet_road_congestion_RD-A-01.pkl",
        trained_at=_ts(0),
        rows=180,
        validation_metrics={"mae": 0.01},
        validation_note="chronological holdout (timestamp-aligned)",
        readiness=_ready(),
    )
    assert ok.status == "trained"
    blocked = RoadForecastTrainOut(
        asset_id="RD-A-01",
        status="insufficient_history",
        model_id="prophet",
        readiness=_ready(sufficient=False),
        explanation="R5.1 readiness failure",
    )
    assert blocked.status == "insufficient_history"
    assert blocked.model_version is None
