"""Phase R5.5.2 — RoadForecastService unit tests (mocked ML/DB boundaries)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.api.schemas.road_forecast import (
    RoadCongestionForecastOut,
    RoadForecastModelStatusOut,
    RoadForecastReadinessOut,
    RoadForecastTrainOut,
)
from app.core.errors import NotFoundError, ValidationAppError
from app.ml.road.baselines import RoadBaselineForecast, RoadForecastPoint
from app.ml.road.constants import (
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_ROAD_PROPHET,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness
from app.ml.road.prophet_model import (
    RoadProphetArtifactError,
    RoadProphetError,
)
from app.services.road_forecast_service import RoadForecastService


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "RD-A-01",
    *,
    sufficient: bool = True,
    zone_id: str = "zone-a",
) -> RoadAssetDataReadiness:
    return RoadAssetDataReadiness(
        asset_id=asset_id,
        zone_id=zone_id,
        first_observed_at=_ts(0),
        last_observed_at=_ts(30),
        raw_reading_count=1000 if sufficient else 20,
        resampled_observation_count=180 if sufficient else 6,
        missing_data_pct=2.0 if sufficient else 95.0,
        sampling_interval="1min",
        sufficient_history=sufficient,
        observed_span_seconds=10800.0 if sufficient else 8800.0,
        readiness_threshold_seconds=7200.0,
        explanation="fixture ready" if sufficient else "only 6 resampled points",
    )


def _series(asset_id: str = "RD-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [0.35] * n,
            "asset_id": asset_id,
        }
    )


def _prophet_fc(asset_id: str = "RD-A-01") -> RoadBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RoadForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_congestion=0.40,
            model_id=MODEL_ID_PROPHET,
            predicted_lower=0.30,
            predicted_upper=0.50,
        )
        for k in range(1, 4)
    )
    return RoadBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PROPHET,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _persist_fc(asset_id: str = "RD-A-01") -> RoadBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RoadForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_congestion=0.35,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for k in range(1, 4)
    )
    return RoadBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PERSISTENCE,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _service() -> RoadForecastService:
    return RoadForecastService(MagicMock())


def _mock_resolve(asset_id: str | None):
    def _resolve(db, *, zone_id=None, asset_id=None):  # type: ignore[no-untyped-def]
        if asset_id is None:
            return ["RD-A-01", "RD-B-01"]
        if asset_id in {"RD-A-01", "RD-B-01", "RD-C-01", "RD-D-01"}:
            return [asset_id]
        return []

    return _resolve


# ---------------------------------------------------------------------------
# Asset resolution
# ---------------------------------------------------------------------------


def test_valid_road_segment_readiness() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
    ):
        out = svc.readiness("RD-A-01")
    assert isinstance(out, RoadForecastReadinessOut)
    assert out.asset_id == "RD-A-01"
    assert out.sufficient_history is True
    assert out.status == "ok"
    assert out.target_metric == TARGET_METRIC_KEY


def test_junction_rejected() -> None:
    svc = _service()
    with patch(
        "app.services.road_forecast_service.resolve_road_segment_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="Road segment not found"):
            svc.readiness("JCT-A-01")


def test_non_road_asset_rejected() -> None:
    svc = _service()
    with patch(
        "app.services.road_forecast_service.resolve_road_segment_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="POP-A-01"):
            svc.forecast("POP-A-01")


# ---------------------------------------------------------------------------
# Readiness gates
# ---------------------------------------------------------------------------


def test_insufficient_readiness_blocks_training() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01", sufficient=False)],
        ),
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
    ):
        out = svc.train("RD-A-01")
    assert isinstance(out, RoadForecastTrainOut)
    assert out.status == "insufficient_history"
    assert out.artifact_path is None
    assert out.model_version is None
    assert out.readiness is not None
    assert out.readiness.status == "insufficient_history"
    train_mock.assert_not_called()


def test_insufficient_readiness_blocks_prediction_no_points() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01", sufficient=False)],
        ),
        patch("app.services.road_forecast_service.load_road_prophet_artifact") as load_mock,
        patch("app.services.road_forecast_service.predict_road_prophet") as predict_mock,
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
    ):
        out = svc.forecast("RD-A-01")
    assert out.status == "insufficient_history"
    assert out.forecast_points == []
    assert out.model_available is False
    assert out.fallback_used is False
    assert out.readiness is not None
    assert out.readiness.status == "insufficient_history"
    load_mock.assert_not_called()
    predict_mock.assert_not_called()
    train_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Prophet / fallback
# ---------------------------------------------------------------------------


def test_prophet_artifact_available() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_ROAD_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40, "end": _ts(39)}
    artifact.zone_id = "zone-a"

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("prophet_road_congestion_RD-A-01.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact",
            return_value=artifact,
        ) as load_mock,
        patch(
            "app.services.road_forecast_service.predict_road_prophet",
            return_value=_prophet_fc("RD-A-01"),
        ),
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
        patch(
            "app.services.road_forecast_service.forecast_persistence"
        ) as persist_mock,
    ):
        out = svc.forecast("RD-A-01", horizon=timedelta(minutes=3))

    assert isinstance(out, RoadCongestionForecastOut)
    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PROPHET
    assert out.fallback_used is False
    assert out.model_available is True
    assert len(out.forecast_points) >= 1
    assert out.readiness is not None and out.readiness.status == "ok"
    assert all(p.timestamp.tzinfo is not None for p in out.forecast_points)
    load_mock.assert_called()
    assert load_mock.call_args.kwargs.get("expected_asset_id") == "RD-A-01"
    train_mock.assert_not_called()
    persist_mock.assert_not_called()


def test_missing_artifact_uses_persistence_fallback() -> None:
    svc = _service()
    missing = Path("missing_prophet_RD-A-01.pkl")
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc("RD-A-01"),
        ),
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact"
        ) as load_mock,
    ):
        out = svc.forecast("RD-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    assert out.fallback_reason is not None
    assert "Prophet" in (out.fallback_reason or "")
    assert out.model_id != MODEL_ID_PROPHET
    train_mock.assert_not_called()
    load_mock.assert_not_called()


def test_expected_asset_id_always_supplied_on_load() -> None:
    svc = _service()
    path = Path("prophet_road_congestion_RD-B-01.pkl")
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_ROAD_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 10}

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-B-01", zone_id="zone-b")],
        ),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact",
            return_value=artifact,
        ) as load_mock,
    ):
        status = svc.status("RD-B-01")

    assert status.artifact_exists is True
    load_mock.assert_called_once()
    assert load_mock.call_args.kwargs["expected_asset_id"] == "RD-B-01"
    assert load_mock.call_args.args[0] == path


def test_no_retraining_during_prediction() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("missing.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
    ):
        svc.forecast("RD-A-01")
    train_mock.assert_not_called()


def test_mismatched_artifact_falls_back_not_silent_prophet() -> None:
    svc = _service()
    path = Path("prophet_road_congestion_RD-A-01.pkl")
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact",
            side_effect=RoadProphetArtifactError("asset mismatch"),
        ),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch("app.services.road_forecast_service.predict_road_prophet") as predict_mock,
    ):
        out = svc.forecast("RD-A-01")

    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    assert "mismatch" in (out.fallback_reason or "").lower()
    predict_mock.assert_not_called()


def test_per_segment_isolation_status_all() -> None:
    svc = _service()

    def readiness_report(*, asset_id=None, **_kwargs):  # type: ignore[no-untyped-def]
        return [_ready_report(asset_id or "RD-A-01", zone_id=f"zone-{asset_id[-1].lower()}")]

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(svc._datasets, "readiness_report", side_effect=readiness_report),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            side_effect=lambda aid: Path(f"prophet_road_congestion_{aid}.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
    ):
        listing = svc.status_all()

    assert {a.asset_id for a in listing.assets} == {"RD-A-01", "RD-B-01"}
    assert all(a.status == "train_required" for a in listing.assets)
    assert all(a.train_required is True for a in listing.assets)


def test_response_consistency_ok_requires_points() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_ROAD_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40}

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("ok.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact",
            return_value=artifact,
        ),
        patch(
            "app.services.road_forecast_service.predict_road_prophet",
            return_value=_prophet_fc(),
        ),
    ):
        out = svc.forecast("RD-A-01")

    # Schema-level consistency already enforced; assert service payload agrees.
    assert out.status == "ok"
    assert out.model_available is True
    assert len(out.forecast_points) > 0
    assert out.readiness is not None
    assert out.readiness.sufficient_history is True
    assert out.readiness.status == "ok"


def test_utc_timestamps_on_forecast_points() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("missing.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
    ):
        out = svc.forecast("RD-A-01")

    assert out.generated_at.tzinfo is not None
    for p in out.forecast_points:
        assert p.timestamp.tzinfo is not None
    for a in out.recent_actual:
        assert a.timestamp.tzinfo is not None


def test_train_success_includes_artifact_path_and_version(tmp_path: Path) -> None:
    svc = _service()
    path = tmp_path / "prophet_road_congestion_RD-A-01.pkl"
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_ROAD_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40, "start": _ts(0), "end": _ts(39)}
    artifact.resample_freq = "1min"
    artifact.zone_id = "zone-a"
    artifact.training_metadata = {
        "validation_metrics": {"mae": 0.01},
        "validation_note": "chronological holdout (timestamp-aligned)",
    }

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=path,
        ),
        patch(
            "app.services.road_forecast_service.train_road_prophet",
            return_value=artifact,
        ) as train_mock,
    ):
        out = svc.train("RD-A-01")

    assert out.status == "trained"
    assert out.artifact_path == path.name
    assert out.model_version == MODEL_VERSION_ROAD_PROPHET
    assert train_mock.call_args.kwargs["require_readiness"] is True
    assert train_mock.call_args.kwargs["asset_id"] == "RD-A-01"


def test_status_model_unavailable_states() -> None:
    svc = _service()
    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01", sufficient=False)],
        ),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("x.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
    ):
        status = svc.status("RD-A-01")

    assert isinstance(status, RoadForecastModelStatusOut)
    assert status.status == "insufficient_history"
    assert status.train_required is False
    assert status.inference == "insufficient_history"


def test_empty_asset_id_validation() -> None:
    svc = _service()
    with pytest.raises(ValidationAppError, match="asset_id"):
        svc.readiness("   ")


def test_prophet_predict_error_falls_back() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_ROAD_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40}

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("ok.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.road_forecast_service.load_road_prophet_artifact",
            return_value=artifact,
        ),
        patch(
            "app.services.road_forecast_service.predict_road_prophet",
            side_effect=RoadProphetError("boom"),
        ),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch("app.services.road_forecast_service.train_road_prophet") as train_mock,
    ):
        out = svc.forecast("RD-A-01")

    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    train_mock.assert_not_called()


def test_database_session_held_without_telemetry_writes() -> None:
    """Service keeps injected Session; forecast path does not commit/add telemetry."""
    db = MagicMock()
    svc = RoadForecastService(db)
    assert svc._db is db

    with (
        patch(
            "app.services.road_forecast_service.resolve_road_segment_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("RD-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("RD-A-01")),
        patch(
            "app.services.road_forecast_service.prophet_road_congestion_path",
            return_value=Path("missing.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.road_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
    ):
        out = svc.forecast("RD-A-01")

    assert out.status == "ok"
    db.commit.assert_not_called()
    db.add.assert_not_called()
    db.rollback.assert_not_called()
    db.close.assert_not_called()  # lifecycle owned by FastAPI get_db, not service
