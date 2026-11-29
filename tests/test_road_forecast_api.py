"""Phase R5.5.3 — Road forecast API router tests (mocked service / DB)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api.deps import db_dep
from app.api.schemas.road_forecast import (
    RoadCongestionForecastOut,
    RoadForecastModelStatusListOut,
    RoadForecastModelStatusOut,
    RoadForecastPointOut,
    RoadForecastReadinessOut,
    RoadForecastTrainOut,
)
from app.core.errors import NotFoundError, ValidationAppError
from app.main import app
from app.ml.road.constants import (
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_ROAD_PROPHET,
    TARGET_METRIC_KEY,
)


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _readiness(
    asset_id: str = "RD-A-01",
    *,
    sufficient: bool = True,
) -> RoadForecastReadinessOut:
    return RoadForecastReadinessOut(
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


def _status(
    asset_id: str = "RD-A-01",
    *,
    status: str = "train_required",
    train_required: bool = True,
) -> RoadForecastModelStatusOut:
    ready = _readiness(asset_id, sufficient=status != "insufficient_history")
    return RoadForecastModelStatusOut(
        asset_id=asset_id,
        zone_id="zone-a",
        model_id=MODEL_ID_PROPHET,
        model_name=MODEL_ID_PROPHET,
        model_version=None,
        expected_model_version=MODEL_VERSION_ROAD_PROPHET,
        status=status,  # type: ignore[arg-type]
        artifact_exists=False,
        artifact_path=f"prophet_road_congestion_{asset_id}.pkl",
        inference=status,
        train_required=train_required,
        readiness=ready,
        explanation="fixture status",
    )


def _forecast(
    asset_id: str = "RD-A-01",
    *,
    model_id: str = MODEL_ID_PROPHET,
    status: str = "ok",
    fallback_used: bool = False,
    points: bool = True,
) -> RoadCongestionForecastOut:
    ready = _readiness(asset_id, sufficient=status != "insufficient_history")
    forecast_points: list[RoadForecastPointOut] = []
    if points and status == "ok":
        forecast_points = [
            RoadForecastPointOut(
                timestamp=_ts(40),
                horizon="1min",
                predicted_congestion=0.40 if model_id == MODEL_ID_PROPHET else 0.35,
            )
        ]
    return RoadCongestionForecastOut(
        asset_id=asset_id,
        zone_id="zone-a",
        model_id=model_id,
        model_name=model_id,
        model_version=MODEL_VERSION_ROAD_PROPHET if model_id == MODEL_ID_PROPHET else None,
        status=status,  # type: ignore[arg-type]
        model_available=bool(forecast_points),
        readiness=ready,
        forecast_horizon="1h @ 1min" if forecast_points else None,
        forecast_interval="1min",
        generated_at=_ts(0),
        forecast_points=forecast_points,
        fallback_used=fallback_used,
        fallback_reason=(
            "Prophet artifact unavailable; persistence baseline used."
            if fallback_used
            else None
        ),
        explanation=(
            "R5.1 readiness failure prevents forecasting."
            if status == "insufficient_history"
            else None
        ),
    )


def _train(
    asset_id: str = "RD-A-01",
    *,
    status: str = "trained",
) -> RoadForecastTrainOut:
    return RoadForecastTrainOut(
        asset_id=asset_id,
        zone_id="zone-a",
        status=status,  # type: ignore[arg-type]
        model_id=MODEL_ID_PROPHET,
        model_name=MODEL_ID_PROPHET,
        model_version=MODEL_VERSION_ROAD_PROPHET if status == "trained" else None,
        artifact_path=(
            f"prophet_road_congestion_{asset_id}.pkl" if status == "trained" else None
        ),
        trained_at=_ts(0) if status == "trained" else None,
        readiness=_readiness(asset_id, sufficient=status != "insufficient_history"),
        explanation=None if status == "trained" else "blocked",
    )


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def mock_db() -> MagicMock:
    return MagicMock(name="Session")


@pytest.fixture()
def api_client(client: TestClient, mock_db: MagicMock):
    """TestClient with db_dep overridden; clears overrides after each test."""

    def _override_db():
        yield mock_db

    app.dependency_overrides[db_dep] = _override_db
    try:
        yield client, mock_db
    finally:
        app.dependency_overrides.clear()


def _install_service(
    monkeypatch: pytest.MonkeyPatch, svc: MagicMock
) -> MagicMock:
    def _factory(db: Any) -> MagicMock:
        svc._injected_db = db
        return svc

    monkeypatch.setattr(
        "app.api.routers.road_forecasts.RoadForecastService",
        _factory,
    )
    return svc


# ---------------------------------------------------------------------------
# OpenAPI / registration
# ---------------------------------------------------------------------------


def test_openapi_includes_road_forecast_routes(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/predictions/road/forecast/status" in paths
    assert "/api/predictions/road/forecast/{asset_id}/status" in paths
    assert "/api/predictions/road/forecast/{asset_id}/readiness" in paths
    assert "/api/predictions/road/forecast/{asset_id}/train" in paths
    assert "/api/predictions/road/forecast/{asset_id}" in paths

    assert "get" in paths["/api/predictions/road/forecast/status"]
    assert "get" in paths["/api/predictions/road/forecast/{asset_id}"]
    assert "post" in paths["/api/predictions/road/forecast/{asset_id}/train"]
    assert "post" not in paths["/api/predictions/road/forecast/{asset_id}"]


def test_road_paths_do_not_collide_with_power_gas(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/predictions/power/forecast" in paths
    assert "/api/predictions/gas/forecast" in paths
    assert "/api/predictions/road/forecast/status" in paths


# ---------------------------------------------------------------------------
# Happy-path endpoints
# ---------------------------------------------------------------------------


def test_all_segment_status(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, mock_db = api_client
    svc = MagicMock()
    listing = RoadForecastModelStatusListOut(
        generated_at=_ts(0),
        assets=[_status("RD-A-01"), _status("RD-B-01")],
    )
    svc.status_all.return_value = listing
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/status")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["utility_kind"] == "road"
    assert {a["asset_id"] for a in body["assets"]} == {"RD-A-01", "RD-B-01"}
    svc.status_all.assert_called_once()
    svc.train.assert_not_called()
    assert svc._injected_db is mock_db


def test_single_segment_status(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.status.return_value = _status("RD-A-01", status="ok", train_required=False)
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/RD-A-01/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["asset_id"] == "RD-A-01"
    assert body["status"] == "ok"
    assert body["target_metric"] == TARGET_METRIC_KEY
    svc.status.assert_called_once_with("RD-A-01")
    svc.train.assert_not_called()


def test_readiness_endpoint(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.readiness.return_value = _readiness("RD-C-01")
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/RD-C-01/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["asset_id"] == "RD-C-01"
    assert body["sufficient_history"] is True
    assert body["status"] == "ok"
    svc.readiness.assert_called_once_with("RD-C-01")
    svc.train.assert_not_called()


def test_explicit_training_endpoint(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.train.return_value = _train("RD-A-01", status="trained")
    _install_service(monkeypatch, svc)

    resp = client.post("/api/predictions/road/forecast/RD-A-01/train")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "trained"
    assert body["model_version"] == MODEL_VERSION_ROAD_PROPHET
    assert body["artifact_path"] == "prophet_road_congestion_RD-A-01.pkl"
    svc.train.assert_called_once_with("RD-A-01")
    svc.forecast.assert_not_called()


def test_forecast_endpoint_prophet(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.forecast.return_value = _forecast("RD-A-01", model_id=MODEL_ID_PROPHET)
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/RD-A-01")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID_PROPHET
    assert body["fallback_used"] is False
    assert body["status"] == "ok"
    assert len(body["forecast_points"]) >= 1
    svc.forecast.assert_called_once_with("RD-A-01")
    svc.train.assert_not_called()


# ---------------------------------------------------------------------------
# Errors and policy
# ---------------------------------------------------------------------------


def test_unknown_asset_returns_404(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.forecast.side_effect = NotFoundError("Road segment not found: UNKNOWN-01")
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/UNKNOWN-01")
    assert resp.status_code == 404
    body = resp.json()
    assert body["code"] == "not_found"
    assert "UNKNOWN-01" in body["detail"]


def test_junction_rejected_404(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.readiness.side_effect = NotFoundError("Road segment not found: JCT-A-01")
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/JCT-A-01/readiness")
    assert resp.status_code == 404
    assert resp.json()["code"] == "not_found"


def test_insufficient_history_forecast_does_not_train(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.forecast.return_value = _forecast(
        "RD-A-01",
        status="insufficient_history",
        points=False,
        model_id=MODEL_ID_PROPHET,
    )
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/RD-A-01")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "insufficient_history"
    assert body["forecast_points"] == []
    assert body["model_available"] is False
    assert body["fallback_used"] is False
    svc.train.assert_not_called()


def test_insufficient_history_train_returns_documented_body(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.train.return_value = _train("RD-A-01", status="insufficient_history")
    _install_service(monkeypatch, svc)

    resp = client.post("/api/predictions/road/forecast/RD-A-01/train")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "insufficient_history"
    assert body["artifact_path"] is None
    svc.train.assert_called_once_with("RD-A-01")


def test_missing_artifact_persistence_fallback(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.forecast.return_value = _forecast(
        "RD-A-01",
        model_id=MODEL_ID_PERSISTENCE,
        fallback_used=True,
    )
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/RD-A-01")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID_PERSISTENCE
    assert body["fallback_used"] is True
    assert body["fallback_reason"]
    assert body["status"] == "ok"
    assert len(body["forecast_points"]) >= 1
    svc.train.assert_not_called()


def test_get_forecast_never_calls_train(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.forecast.return_value = _forecast()
    svc.status.return_value = _status(status="ok", train_required=False)
    svc.readiness.return_value = _readiness()
    svc.status_all.return_value = RoadForecastModelStatusListOut(
        generated_at=_ts(0), assets=[]
    )
    _install_service(monkeypatch, svc)

    assert client.get("/api/predictions/road/forecast/status").status_code == 200
    assert client.get("/api/predictions/road/forecast/RD-A-01/status").status_code == 200
    assert (
        client.get("/api/predictions/road/forecast/RD-A-01/readiness").status_code
        == 200
    )
    assert client.get("/api/predictions/road/forecast/RD-A-01").status_code == 200
    svc.train.assert_not_called()


def test_post_train_called_exactly_once(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.train.return_value = _train()
    _install_service(monkeypatch, svc)

    resp = client.post("/api/predictions/road/forecast/RD-B-01/train")
    assert resp.status_code == 200
    assert svc.train.call_count == 1
    svc.train.assert_called_once_with("RD-B-01")


def test_validation_error_maps_to_422(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    svc = MagicMock()
    svc.readiness.side_effect = ValidationAppError("asset_id is required")
    _install_service(monkeypatch, svc)

    resp = client.get("/api/predictions/road/forecast/%20%20/readiness")
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "validation_error"


def test_db_dependency_injected_into_service(
    api_client: tuple[TestClient, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, mock_db = api_client
    captured: dict[str, Any] = {}

    class _Svc:
        def __init__(self, db: Any) -> None:
            captured["db"] = db

        def status_all(self) -> RoadForecastModelStatusListOut:
            return RoadForecastModelStatusListOut(generated_at=_ts(0), assets=[])

    monkeypatch.setattr("app.api.routers.road_forecasts.RoadForecastService", _Svc)
    resp = client.get("/api/predictions/road/forecast/status")
    assert resp.status_code == 200
    assert captured["db"] is mock_db
