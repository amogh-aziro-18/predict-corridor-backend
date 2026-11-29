"""Phase U2.13.2 — Renewables Prophet forecast service + API (mocked boundaries)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.deps import db_dep
from app.api.schemas.renewables_forecast import (
    RenewablesActivePowerForecastOut,
    RenewablesForecastModelStatusOut,
    RenewablesForecastPointOut,
    RenewablesForecastReadinessOut,
    RenewablesForecastTrainOut,
)
from app.core.errors import NotFoundError
from app.main import app
from app.ml.artifacts import prophet_renewables_active_power_path
from app.ml.renewables.baselines import (
    RenewablesBaselineForecast,
    RenewablesForecastPoint,
)
from app.ml.renewables.constants import (
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RENEWABLES_PROPHET,
    PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE,
    TARGET_METRIC_KEY,
)
from app.ml.renewables.dataset import RenewablesGenerationDataReadiness
from app.ml.renewables.prophet_model import RenewablesProphetArtifactError
from app.services.renewables_forecast_service import RenewablesForecastService

prophet = pytest.importorskip("prophet")  # noqa: F841 — skip suite if prophet missing


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "SOL-A-01",
    *,
    sufficient: bool = True,
    zone_id: str = "zone-a",
    asset_type: str = "solar_array",
) -> RenewablesGenerationDataReadiness:
    return RenewablesGenerationDataReadiness(
        asset_id=asset_id,
        zone_id=zone_id,
        asset_type=asset_type,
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


def _series(asset_id: str = "SOL-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [180.0] * n,
            "asset_id": asset_id,
        }
    )


def _prophet_fc(asset_id: str = "SOL-A-01") -> RenewablesBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RenewablesForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_active_power_kw=185.0,
            model_id=MODEL_ID_PROPHET,
            predicted_lower=160.0,
            predicted_upper=200.0,
        )
        for k in range(1, 4)
    )
    return RenewablesBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PROPHET,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _persist_fc(asset_id: str = "SOL-A-01") -> RenewablesBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RenewablesForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_active_power_kw=180.0,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for k in range(1, 4)
    )
    return RenewablesBaselineForecast(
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
    generation = {
        "SOL-A-01",
        "SOL-B-01",
        "SOL-C-01",
        "SOL-D-01",
        "WT-A-01",
        "WT-B-01",
        "WT-C-01",
        "WT-D-01",
    }

    def _resolve(db, *, zone_id=None, asset_id=None, asset_type=None):  # type: ignore[no-untyped-def]
        if asset_id is None:
            return sorted(generation)
        if asset_id in generation:
            return [asset_id]
        return []

    return _resolve


def _service() -> RenewablesForecastService:
    return RenewablesForecastService(MagicMock())


# ---------------------------------------------------------------------------
# Constants / artifact path
# ---------------------------------------------------------------------------


def test_artifact_path_template_matches_contract() -> None:
    path = prophet_renewables_active_power_path("SOL-A-01")
    assert path.name == "prophet_renewables_active_power_SOL-A-01.pkl"
    assert (
        PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE
        == "prophet_renewables_active_power_{asset_id}.pkl"
    )
    assert MODEL_VERSION_RENEWABLES_PROPHET == "renewables_active_power_prophet_v1"


# ---------------------------------------------------------------------------
# Service — asset resolution / readiness
# ---------------------------------------------------------------------------


def test_inv_and_non_generation_asset_rejected() -> None:
    svc = _service()
    with patch(
        "app.services.renewables_forecast_service.resolve_generation_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="INV-A-01"):
            svc.forecast("INV-A-01")
        with pytest.raises(NotFoundError, match="HVAC-A-01"):
            svc.readiness("HVAC-A-01")


def test_insufficient_readiness_blocks_training() -> None:
    svc = _service()
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01", sufficient=False)],
        ),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
    ):
        out = svc.train("SOL-A-01")
    assert isinstance(out, RenewablesForecastTrainOut)
    assert out.status == "insufficient_history"
    assert out.artifact_path is None
    train_mock.assert_not_called()


def test_insufficient_readiness_blocks_prediction_no_points() -> None:
    svc = _service()
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01", sufficient=False)],
        ),
        patch(
            "app.services.renewables_forecast_service.load_renewables_active_power_prophet_artifact"
        ) as load_mock,
        patch(
            "app.services.renewables_forecast_service.predict_renewables_active_power_prophet"
        ) as predict_mock,
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("SOL-A-01")
    assert out.status == "insufficient_history"
    assert out.forecast_points == []
    assert out.fallback_used is False
    load_mock.assert_not_called()
    predict_mock.assert_not_called()
    train_mock.assert_not_called()


def test_status_train_required_when_no_artifact() -> None:
    svc = _service()
    missing = Path("prophet_renewables_active_power_SOL-A-01.pkl")
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01")],
        ),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
    ):
        out = svc.status("SOL-A-01")
    assert out.status == "train_required"
    assert out.train_required is True
    assert out.artifact_exists is False
    assert out.readiness is not None
    assert out.readiness.sufficient_history is True


def test_prophet_artifact_available_no_retrain() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_RENEWABLES_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40, "end": _ts(39)}
    artifact.zone_id = "zone-a"

    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("SOL-A-01")),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=Path("prophet_renewables_active_power_SOL-A-01.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.renewables_forecast_service.load_renewables_active_power_prophet_artifact",
            return_value=artifact,
        ) as load_mock,
        patch(
            "app.services.renewables_forecast_service.predict_renewables_active_power_prophet",
            return_value=_prophet_fc("SOL-A-01"),
        ),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
        patch(
            "app.services.renewables_forecast_service.forecast_persistence"
        ) as persist_mock,
    ):
        out = svc.forecast("SOL-A-01", horizon=timedelta(minutes=3))
        out2 = svc.forecast("SOL-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PROPHET
    assert out.fallback_used is False
    assert len(out.forecast_points) >= 1
    assert out2.model_id == MODEL_ID_PROPHET
    assert load_mock.call_args.kwargs.get("expected_asset_id") == "SOL-A-01"
    train_mock.assert_not_called()
    persist_mock.assert_not_called()


def test_missing_artifact_uses_persistence_fallback() -> None:
    svc = _service()
    missing = Path("missing_prophet_SOL-A-01.pkl")
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("SOL-A-01")),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.renewables_forecast_service.forecast_persistence",
            return_value=_persist_fc("SOL-A-01"),
        ),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("SOL-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    assert out.fallback_reason is not None
    assert "Prophet" in (out.fallback_reason or "")
    train_mock.assert_not_called()


def test_mismatched_artifact_falls_back_not_silent_prophet() -> None:
    svc = _service()
    path = Path("prophet_renewables_active_power_SOL-A-01.pkl")
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("SOL-A-01")),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.renewables_forecast_service.load_renewables_active_power_prophet_artifact",
            side_effect=RenewablesProphetArtifactError("asset mismatch"),
        ),
        patch(
            "app.services.renewables_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch(
            "app.services.renewables_forecast_service.predict_renewables_active_power_prophet"
        ) as predict_mock,
    ):
        out = svc.forecast("SOL-A-01")

    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    predict_mock.assert_not_called()


def test_train_writes_when_ready() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_RENEWABLES_PROPHET
    artifact.trained_at = _ts(0)
    artifact.resample_freq = "1min"
    artifact.zone_id = "zone-a"
    artifact.training_window = {"rows": 40}
    artifact.training_metadata = {"validation_metrics": {}}

    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("WT-B-01", asset_type="wind_turbine")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("WT-B-01")),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=Path("prophet_renewables_active_power_WT-B-01.pkl"),
        ),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet",
            return_value=artifact,
        ) as train_mock,
    ):
        out = svc.train("WT-B-01")

    assert out.status == "trained"
    assert out.model_version == MODEL_VERSION_RENEWABLES_PROPHET
    assert out.artifact_path == "prophet_renewables_active_power_WT-B-01.pkl"
    train_mock.assert_called_once()


def test_forecast_does_not_mutate_health_side_effects() -> None:
    """Service must not write asset health / alerts (no DB mutation helpers called)."""
    svc = _service()
    db = MagicMock()
    svc._db = db
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01", sufficient=False)],
        ),
    ):
        svc.forecast("SOL-A-01")
    assert not db.commit.called
    assert not db.flush.called


# ---------------------------------------------------------------------------
# API router (mocked service)
# ---------------------------------------------------------------------------


def _api_readiness(
    asset_id: str = "SOL-A-01", *, sufficient: bool = True
) -> RenewablesForecastReadinessOut:
    return RenewablesForecastReadinessOut(
        asset_id=asset_id,
        zone_id="zone-a",
        asset_type="solar_array",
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
    asset_id: str = "SOL-A-01",
    *,
    model_id: str = MODEL_ID_PROPHET,
    status: str = "ok",
    fallback_used: bool = False,
) -> RenewablesActivePowerForecastOut:
    ready = _api_readiness(asset_id, sufficient=status != "insufficient_history")
    points: list[RenewablesForecastPointOut] = []
    if status == "ok":
        points = [
            RenewablesForecastPointOut(
                timestamp=_ts(40),
                horizon="1min",
                predicted_active_power_kw=(
                    185.0 if model_id == MODEL_ID_PROPHET else 180.0
                ),
            )
        ]
    return RenewablesActivePowerForecastOut(
        asset_id=asset_id,
        zone_id="zone-a",
        asset_type="solar_array",
        model_id=model_id,
        model_name=model_id,
        model_version=(
            MODEL_VERSION_RENEWABLES_PROPHET if model_id == MODEL_ID_PROPHET else None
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
    from app.api.schemas.renewables_forecast import RenewablesForecastModelStatusListOut

    mock_svc = MagicMock()
    mock_svc.status_all.return_value = RenewablesForecastModelStatusListOut(
        generated_at=_ts(0), assets=[]
    )
    mock_svc.status.return_value = RenewablesForecastModelStatusOut(
        asset_id="SOL-A-01",
        model_id=MODEL_ID_PROPHET,
        status="train_required",
        artifact_exists=False,
        inference="train_required",
        train_required=True,
        readiness=_api_readiness(),
        expected_model_version=MODEL_VERSION_RENEWABLES_PROPHET,
    )
    mock_svc.readiness.return_value = _api_readiness()
    mock_svc.train.return_value = RenewablesForecastTrainOut(
        asset_id="SOL-A-01",
        status="trained",
        model_version=MODEL_VERSION_RENEWABLES_PROPHET,
        artifact_path="prophet_renewables_active_power_SOL-A-01.pkl",
        readiness=_api_readiness(),
    )
    mock_svc.forecast.return_value = _api_forecast(fallback_used=False)

    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr(
        "app.api.routers.renewables_forecasts.RenewablesForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/renewables/forecast/status")
        assert r.status_code == 200
        r = client.get("/api/predictions/renewables/forecast/SOL-A-01/status")
        assert r.status_code == 200
        body = r.json()
        assert body["train_required"] is True
        r = client.get("/api/predictions/renewables/forecast/SOL-A-01/readiness")
        assert r.status_code == 200
        r = client.post("/api/predictions/renewables/forecast/SOL-A-01/train")
        assert r.status_code == 200
        assert r.json()["status"] == "trained"
        r = client.get("/api/predictions/renewables/forecast/SOL-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PROPHET
        assert body["fallback_used"] is False
        assert body["target_metric"] == "active_power_kw"
        assert body["utility_kind"] == "renewables"
    finally:
        app.dependency_overrides.clear()


def test_api_inv_returns_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_svc = MagicMock()
    mock_svc.forecast.side_effect = NotFoundError(
        "Renewables generation asset not found (SOL/WT only; INV excluded): INV-A-01"
    )

    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr(
        "app.api.routers.renewables_forecasts.RenewablesForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/renewables/forecast/INV-A-01")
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
        "app.api.routers.renewables_forecasts.RenewablesForecastService",
        _factory,
    )
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/renewables/forecast/SOL-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PERSISTENCE
        assert body["fallback_used"] is True
        assert body["forecast_points"]
    finally:
        app.dependency_overrides.clear()
