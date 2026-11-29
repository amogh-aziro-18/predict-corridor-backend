"""Phase U1.13.2 — Buildings HVAC Prophet forecast service + API (mocked boundaries)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.deps import db_dep
from app.api.schemas.buildings_forecast import (
    BuildingsForecastModelStatusOut,
    BuildingsForecastPointOut,
    BuildingsForecastReadinessOut,
    BuildingsForecastTrainOut,
    BuildingsHvacLoadForecastOut,
)
from app.core.errors import NotFoundError
from app.main import app
from app.ml.buildings.baselines import BuildingsBaselineForecast, BuildingsForecastPoint
from app.ml.buildings.constants import (
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_BUILDINGS_PROPHET,
    TARGET_METRIC_KEY,
)
from app.ml.buildings.dataset import BuildingsHvacDataReadiness
from app.ml.buildings.prophet_model import BuildingsProphetArtifactError
from app.services.buildings_forecast_service import BuildingsForecastService

prophet = pytest.importorskip("prophet")  # noqa: F841 — skip suite if prophet missing


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "HVAC-A-01",
    *,
    sufficient: bool = True,
    zone_id: str = "zone-a",
) -> BuildingsHvacDataReadiness:
    return BuildingsHvacDataReadiness(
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


def _series(asset_id: str = "HVAC-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [55.0] * n,
            "asset_id": asset_id,
        }
    )


def _prophet_fc(asset_id: str = "HVAC-A-01") -> BuildingsBaselineForecast:
    origin = _ts(39)
    points = tuple(
        BuildingsForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_hvac_load_pct=58.0,
            model_id=MODEL_ID_PROPHET,
            predicted_lower=50.0,
            predicted_upper=65.0,
        )
        for k in range(1, 4)
    )
    return BuildingsBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PROPHET,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _persist_fc(asset_id: str = "HVAC-A-01") -> BuildingsBaselineForecast:
    origin = _ts(39)
    points = tuple(
        BuildingsForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_hvac_load_pct=55.0,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for k in range(1, 4)
    )
    return BuildingsBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PERSISTENCE,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _mock_resolve(_asset_id: str | None = None):
    def _resolve(db, *, zone_id=None, asset_id=None):  # type: ignore[no-untyped-def]
        if asset_id is None:
            return ["HVAC-A-01", "HVAC-B-01", "HVAC-C-01", "HVAC-D-01"]
        if asset_id in {"HVAC-A-01", "HVAC-B-01", "HVAC-C-01", "HVAC-D-01"}:
            return [asset_id]
        return []

    return _resolve


def _service() -> BuildingsForecastService:
    return BuildingsForecastService(MagicMock())


# ---------------------------------------------------------------------------
# Service — asset resolution / readiness
# ---------------------------------------------------------------------------


def test_non_hvac_asset_rejected() -> None:
    svc = _service()
    with patch(
        "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="ADM-A-01"):
            svc.forecast("ADM-A-01")
        with pytest.raises(NotFoundError, match="FIRE-A-01"):
            svc.readiness("FIRE-A-01")


def test_insufficient_readiness_blocks_training() -> None:
    svc = _service()
    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01", sufficient=False)],
        ),
        patch(
            "app.services.buildings_forecast_service.train_buildings_hvac_prophet"
        ) as train_mock,
    ):
        out = svc.train("HVAC-A-01")
    assert isinstance(out, BuildingsForecastTrainOut)
    assert out.status == "insufficient_history"
    assert out.artifact_path is None
    train_mock.assert_not_called()


def test_insufficient_readiness_blocks_prediction_no_points() -> None:
    svc = _service()
    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01", sufficient=False)],
        ),
        patch(
            "app.services.buildings_forecast_service.load_buildings_hvac_prophet_artifact"
        ) as load_mock,
        patch(
            "app.services.buildings_forecast_service.predict_buildings_hvac_prophet"
        ) as predict_mock,
        patch(
            "app.services.buildings_forecast_service.train_buildings_hvac_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("HVAC-A-01")
    assert out.status == "insufficient_history"
    assert out.forecast_points == []
    assert out.fallback_used is False
    load_mock.assert_not_called()
    predict_mock.assert_not_called()
    train_mock.assert_not_called()


def test_prophet_artifact_available_no_retrain() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_BUILDINGS_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40, "end": _ts(39)}
    artifact.zone_id = "zone-a"

    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("HVAC-A-01")),
        patch(
            "app.services.buildings_forecast_service.prophet_buildings_hvac_load_path",
            return_value=Path("prophet_buildings_hvac_load_HVAC-A-01.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.buildings_forecast_service.load_buildings_hvac_prophet_artifact",
            return_value=artifact,
        ) as load_mock,
        patch(
            "app.services.buildings_forecast_service.predict_buildings_hvac_prophet",
            return_value=_prophet_fc("HVAC-A-01"),
        ),
        patch(
            "app.services.buildings_forecast_service.train_buildings_hvac_prophet"
        ) as train_mock,
        patch(
            "app.services.buildings_forecast_service.forecast_persistence"
        ) as persist_mock,
    ):
        out = svc.forecast("HVAC-A-01", horizon=timedelta(minutes=3))
        out2 = svc.forecast("HVAC-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PROPHET
    assert out.fallback_used is False
    assert len(out.forecast_points) >= 1
    assert out2.model_id == MODEL_ID_PROPHET
    assert load_mock.call_args.kwargs.get("expected_asset_id") == "HVAC-A-01"
    train_mock.assert_not_called()
    persist_mock.assert_not_called()


def test_missing_artifact_uses_persistence_fallback() -> None:
    svc = _service()
    missing = Path("missing_prophet_HVAC-A-01.pkl")
    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("HVAC-A-01")),
        patch(
            "app.services.buildings_forecast_service.prophet_buildings_hvac_load_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.buildings_forecast_service.forecast_persistence",
            return_value=_persist_fc("HVAC-A-01"),
        ),
        patch(
            "app.services.buildings_forecast_service.train_buildings_hvac_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("HVAC-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    assert out.fallback_reason is not None
    assert "Prophet" in (out.fallback_reason or "")
    train_mock.assert_not_called()


def test_mismatched_artifact_falls_back_not_silent_prophet() -> None:
    svc = _service()
    path = Path("prophet_buildings_hvac_load_HVAC-A-01.pkl")
    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("HVAC-A-01")),
        patch(
            "app.services.buildings_forecast_service.prophet_buildings_hvac_load_path",
            return_value=path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.buildings_forecast_service.load_buildings_hvac_prophet_artifact",
            side_effect=BuildingsProphetArtifactError("asset mismatch"),
        ),
        patch(
            "app.services.buildings_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch(
            "app.services.buildings_forecast_service.predict_buildings_hvac_prophet"
        ) as predict_mock,
    ):
        out = svc.forecast("HVAC-A-01")

    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    predict_mock.assert_not_called()


def test_train_writes_when_ready() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_BUILDINGS_PROPHET
    artifact.trained_at = _ts(0)
    artifact.resample_freq = "1min"
    artifact.zone_id = "zone-a"
    artifact.training_window = {"rows": 40}
    artifact.training_metadata = {"validation_metrics": {}}

    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("HVAC-A-01")),
        patch(
            "app.services.buildings_forecast_service.prophet_buildings_hvac_load_path",
            return_value=Path("prophet_buildings_hvac_load_HVAC-A-01.pkl"),
        ),
        patch(
            "app.services.buildings_forecast_service.train_buildings_hvac_prophet",
            return_value=artifact,
        ) as train_mock,
    ):
        out = svc.train("HVAC-A-01")

    assert out.status == "trained"
    assert out.model_version == MODEL_VERSION_BUILDINGS_PROPHET
    assert out.artifact_path == "prophet_buildings_hvac_load_HVAC-A-01.pkl"
    train_mock.assert_called_once()


def test_forecast_does_not_mutate_health_side_effects() -> None:
    """Service must not write asset health / alerts (no DB mutation helpers called)."""
    svc = _service()
    db = MagicMock()
    svc._db = db
    with (
        patch(
            "app.services.buildings_forecast_service.resolve_hvac_plant_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("HVAC-A-01", sufficient=False)],
        ),
    ):
        svc.forecast("HVAC-A-01")
    # No commit / flush / execute for health mutation.
    assert not db.commit.called
    assert not db.flush.called


# ---------------------------------------------------------------------------
# API router (mocked service)
# ---------------------------------------------------------------------------


def _api_readiness(
    asset_id: str = "HVAC-A-01", *, sufficient: bool = True
) -> BuildingsForecastReadinessOut:
    return BuildingsForecastReadinessOut(
        asset_id=asset_id,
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
        target_metric=TARGET_METRIC_KEY,
    )


def _api_forecast(
    asset_id: str = "HVAC-A-01",
    *,
    model_id: str = MODEL_ID_PROPHET,
    status: str = "ok",
    fallback_used: bool = False,
) -> BuildingsHvacLoadForecastOut:
    ready = _api_readiness(asset_id, sufficient=status != "insufficient_history")
    points: list[BuildingsForecastPointOut] = []
    if status == "ok":
        points = [
            BuildingsForecastPointOut(
                timestamp=_ts(40),
                horizon="1min",
                predicted_hvac_load_pct=58.0 if model_id == MODEL_ID_PROPHET else 55.0,
            )
        ]
    return BuildingsHvacLoadForecastOut(
        asset_id=asset_id,
        zone_id="zone-a",
        model_id=model_id,
        model_name=model_id,
        model_version=(
            MODEL_VERSION_BUILDINGS_PROPHET if model_id == MODEL_ID_PROPHET else None
        ),
        status=status,  # type: ignore[arg-type]
        model_available=bool(points),
        readiness=ready,
        forecast_horizon="1h @ 1min" if points else None,
        forecast_interval="1min",
        generated_at=_ts(0),
        forecast_points=points,
        fallback_used=fallback_used,
        fallback_reason=(
            "Prophet artifact unavailable; persistence baseline used."
            if fallback_used
            else None
        ),
    )


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_api_routes_exist(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_svc = MagicMock()
    mock_svc.status_all.return_value = MagicMock(
        model_dump=lambda: {
            "utility_kind": "buildings",
            "target_metric": "hvac_load_pct",
            "generated_at": _ts(0).isoformat(),
            "assets": [],
        }
    )
    # Use real pydantic objects for response validation.
    from app.api.schemas.buildings_forecast import BuildingsForecastModelStatusListOut

    mock_svc.status_all.return_value = BuildingsForecastModelStatusListOut(
        generated_at=_ts(0), assets=[]
    )
    mock_svc.status.return_value = BuildingsForecastModelStatusOut(
        asset_id="HVAC-A-01",
        model_id=MODEL_ID_PROPHET,
        status="train_required",
        artifact_exists=False,
        inference="train_required",
        train_required=True,
        readiness=_api_readiness(),
        expected_model_version=MODEL_VERSION_BUILDINGS_PROPHET,
    )
    mock_svc.readiness.return_value = _api_readiness()
    mock_svc.train.return_value = BuildingsForecastTrainOut(
        asset_id="HVAC-A-01",
        status="trained",
        model_version=MODEL_VERSION_BUILDINGS_PROPHET,
        artifact_path="prophet_buildings_hvac_load_HVAC-A-01.pkl",
        readiness=_api_readiness(),
    )
    mock_svc.forecast.return_value = _api_forecast(fallback_used=False)

    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr(
        "app.api.routers.buildings_forecasts.BuildingsForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/buildings/forecast/status")
        assert r.status_code == 200
        r = client.get("/api/predictions/buildings/forecast/HVAC-A-01/status")
        assert r.status_code == 200
        r = client.get("/api/predictions/buildings/forecast/HVAC-A-01/readiness")
        assert r.status_code == 200
        r = client.post("/api/predictions/buildings/forecast/HVAC-A-01/train")
        assert r.status_code == 200
        assert r.json()["status"] == "trained"
        r = client.get("/api/predictions/buildings/forecast/HVAC-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PROPHET
        assert body["fallback_used"] is False
    finally:
        app.dependency_overrides.clear()


def test_api_non_hvac_returns_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_svc = MagicMock()
    mock_svc.forecast.side_effect = NotFoundError(
        "Buildings HVAC plant not found: ADM-A-01"
    )

    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr(
        "app.api.routers.buildings_forecasts.BuildingsForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/buildings/forecast/ADM-A-01")
        assert r.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_api_persistence_fallback_payload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_svc = MagicMock()
    mock_svc.forecast.return_value = _api_forecast(
        model_id=MODEL_ID_PERSISTENCE, fallback_used=True
    )

    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr(
        "app.api.routers.buildings_forecasts.BuildingsForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/buildings/forecast/HVAC-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PERSISTENCE
        assert body["fallback_used"] is True
        assert body["forecast_points"]
    finally:
        app.dependency_overrides.clear()
