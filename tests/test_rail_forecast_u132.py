"""Phase U4.13.2 — Rail traction load Prophet forecast service + API (mocked boundaries)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.deps import db_dep
from app.api.schemas.rail_forecast import (
    RailForecastModelStatusListOut,
    RailForecastModelStatusOut,
    RailForecastPointOut,
    RailForecastReadinessOut,
    RailForecastTrainOut,
    RailTractionLoadForecastOut,
)
from app.core.errors import NotFoundError
from app.main import app
from app.ml.artifacts import (
    ARTIFACT_NAMES,
    PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE,
    prophet_rail_traction_load_path,
)
from app.ml.rail.baselines import (
    RailBaselineForecast,
    RailForecastPoint,
    forecast_persistence,
    prepare_traction_load_series,
)
from app.ml.rail.constants import (
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RAIL_PROPHET,
    TARGET_METRIC_KEY,
)
from app.ml.rail.dataset import RailTractionDataReadiness
from app.ml.rail.prophet_model import (
    RailProphetArtifactError,
    RailProphetInsufficientHistoryError,
    load_rail_traction_prophet_artifact,
    predict_rail_traction_prophet,
    train_rail_traction_prophet,
)
from app.services.rail_forecast_service import RailForecastService

prophet = pytest.importorskip("prophet")  # noqa: F841 — skip suite if prophet missing

_TRAC_IDS = ["TRAC-A-01", "TRAC-B-01", "TRAC-C-01", "TRAC-D-01"]


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "TRAC-A-01",
    *,
    sufficient: bool = True,
    zone_id: str = "zone-a",
) -> RailTractionDataReadiness:
    return RailTractionDataReadiness(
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


def _series(asset_id: str = "TRAC-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [55.0] * n,
            "asset_id": asset_id,
        }
    )


def _varied_series(asset_id: str = "TRAC-A-01", n: int = 60) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [50.0 + (i % 7) * 1.5 for i in range(n)],
            "asset_id": asset_id,
        }
    )


def _prophet_fc(asset_id: str = "TRAC-A-01") -> RailBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RailForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_traction_load_pct=58.0,
            model_id=MODEL_ID_PROPHET,
            predicted_lower=50.0,
            predicted_upper=65.0,
        )
        for k in range(1, 4)
    )
    return RailBaselineForecast(
        asset_id=asset_id,
        model_id=MODEL_ID_PROPHET,
        status="ok",
        generated_at=_ts(0),
        origin_time=origin,
        forecast_horizon="3min @ 1min",
        forecast_interval="1min",
        points=points,
    )


def _persist_fc(asset_id: str = "TRAC-A-01") -> RailBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RailForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_traction_load_pct=55.0,
            model_id=MODEL_ID_PERSISTENCE,
        )
        for k in range(1, 4)
    )
    return RailBaselineForecast(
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
            return list(_TRAC_IDS)
        if asset_id in _TRAC_IDS:
            return [asset_id]
        return []

    return _resolve


def _service() -> RailForecastService:
    return RailForecastService(MagicMock())


# ---------------------------------------------------------------------------
# Artifacts / baselines
# ---------------------------------------------------------------------------


def test_artifact_path_template_and_registry(tmp_path: Path) -> None:
    path = prophet_rail_traction_load_path("TRAC-A-01", directory=tmp_path)
    assert path == tmp_path / "prophet_rail_traction_load_TRAC-A-01.pkl"
    assert (
        ARTIFACT_NAMES["prophet_rail_traction_load"]
        == PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE
    )
    with pytest.raises(ValueError):
        prophet_rail_traction_load_path("   ")


def test_persistence_baseline_clamps_and_holds_latest() -> None:
    frame = _series("TRAC-A-01", n=10)
    frame.loc[frame.index[-1], TARGET_METRIC_KEY] = 72.5
    fc = forecast_persistence(
        frame, asset_id="TRAC-A-01", horizon=timedelta(minutes=3), interval="1min"
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PERSISTENCE
    assert len(fc.points) == 3
    assert all(p.predicted_traction_load_pct == 72.5 for p in fc.points)


def test_prepare_series_drops_out_of_range_and_other_assets() -> None:
    frame = pd.concat([_series("TRAC-A-01", 5), _series("TRAC-B-01", 5)])
    frame.loc[frame.index[0], TARGET_METRIC_KEY] = 140.0
    out = prepare_traction_load_series(frame, asset_id="TRAC-A-01")
    assert set(out["asset_id"]) == {"TRAC-A-01"}
    assert len(out) == 4
    assert out[TARGET_METRIC_KEY].between(0, 100).all()


def test_persistence_empty_history_is_insufficient() -> None:
    fc = forecast_persistence(pd.DataFrame(), asset_id="TRAC-A-01")
    assert fc.status == "insufficient_history"
    assert fc.points == ()


# ---------------------------------------------------------------------------
# Prophet model (real fit, small)
# ---------------------------------------------------------------------------


def test_train_rejects_non_trac_asset_ids() -> None:
    for bad in ("SIG-A-01", "SID-A-01", "TRM-A-01", "TRAC-", " TRAC-A-01"):
        with pytest.raises(ValueError):
            train_rail_traction_prophet(
                _series("TRAC-A-01"), asset_id=bad, require_readiness=False
            )


def test_train_requires_readiness() -> None:
    with pytest.raises(RailProphetInsufficientHistoryError):
        train_rail_traction_prophet(_series(), asset_id="TRAC-A-01")
    with pytest.raises(RailProphetInsufficientHistoryError):
        train_rail_traction_prophet(
            _series(),
            asset_id="TRAC-A-01",
            readiness=_ready_report("TRAC-A-01", sufficient=False),
        )


def test_train_insufficient_points_raises() -> None:
    with pytest.raises(RailProphetInsufficientHistoryError):
        train_rail_traction_prophet(
            _series(n=5),
            asset_id="TRAC-A-01",
            readiness=_ready_report("TRAC-A-01"),
        )


def test_train_writes_artifact_and_predicts(tmp_path: Path) -> None:
    artifact = train_rail_traction_prophet(
        _varied_series("TRAC-A-01", n=60),
        asset_id="TRAC-A-01",
        readiness=_ready_report("TRAC-A-01"),
        artifact_dir=tmp_path,
    )
    path = prophet_rail_traction_load_path("TRAC-A-01", directory=tmp_path)
    assert path.exists()
    assert artifact.model_version == MODEL_VERSION_RAIL_PROPHET

    loaded = load_rail_traction_prophet_artifact(path, expected_asset_id="TRAC-A-01")
    assert loaded.asset_id == "TRAC-A-01"
    assert loaded.target_metric == TARGET_METRIC_KEY

    fc = predict_rail_traction_prophet(loaded, horizon=timedelta(minutes=5))
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
    assert len(fc.points) == 5
    for p in fc.points:
        assert 0.0 <= p.predicted_traction_load_pct <= 100.0
        assert p.predicted_lower <= p.predicted_traction_load_pct <= p.predicted_upper

    with pytest.raises(RailProphetArtifactError, match="asset mismatch"):
        load_rail_traction_prophet_artifact(path, expected_asset_id="TRAC-B-01")


def test_load_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(RailProphetArtifactError):
        load_rail_traction_prophet_artifact(tmp_path / "nope.pkl")


# ---------------------------------------------------------------------------
# Service — asset resolution / readiness
# ---------------------------------------------------------------------------


def test_non_trac_asset_rejected() -> None:
    svc = _service()
    with patch(
        "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="SIG-A-01"):
            svc.forecast("SIG-A-01")
        with pytest.raises(NotFoundError, match="SID-A-01"):
            svc.readiness("SID-A-01")
        with pytest.raises(NotFoundError, match="SIG-A-01"):
            svc.train("SIG-A-01")
        with pytest.raises(NotFoundError, match="SIG-A-01"):
            svc.status("SIG-A-01")


def test_readiness_ok_shape() -> None:
    svc = _service()
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
    ):
        out = svc.readiness("TRAC-A-01")
    assert out.status == "ok"
    assert out.sufficient_history is True
    assert out.utility_kind == "rail"
    assert out.asset_type == "traction_substation"
    assert out.target_metric == TARGET_METRIC_KEY


def test_status_train_required_without_artifact() -> None:
    svc = _service()
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=Path("missing_prophet_rail_TRAC-A-01.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
    ):
        out = svc.status("TRAC-A-01")
    assert out.status == "train_required"
    assert out.train_required is True
    assert out.expected_model_version == MODEL_VERSION_RAIL_PROPHET


def test_status_all_lists_only_resolved_trac() -> None:
    svc = _service()
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            side_effect=lambda asset_id=None, **_: [_ready_report(asset_id)],
        ),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=Path("missing_prophet_rail.pkl"),
        ),
        patch.object(Path, "exists", return_value=False),
    ):
        out = svc.status_all()
    assert [a.asset_id for a in out.assets] == _TRAC_IDS
    assert all(a.asset_id.startswith("TRAC-") for a in out.assets)


def test_insufficient_readiness_blocks_training() -> None:
    svc = _service()
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01", sufficient=False)],
        ),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
    ):
        out = svc.train("TRAC-A-01")
    assert isinstance(out, RailForecastTrainOut)
    assert out.status == "insufficient_history"
    assert out.artifact_path is None
    train_mock.assert_not_called()


def test_insufficient_readiness_blocks_prediction_no_points() -> None:
    svc = _service()
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01", sufficient=False)],
        ),
        patch(
            "app.services.rail_forecast_service.load_rail_traction_prophet_artifact"
        ) as load_mock,
        patch(
            "app.services.rail_forecast_service.predict_rail_traction_prophet"
        ) as predict_mock,
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("TRAC-A-01")
    assert out.status == "insufficient_history"
    assert out.forecast_points == []
    assert out.fallback_used is False
    load_mock.assert_not_called()
    predict_mock.assert_not_called()
    train_mock.assert_not_called()


def test_prophet_artifact_available_no_retrain() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_RAIL_PROPHET
    artifact.trained_at = _ts(0)
    artifact.training_window = {"rows": 40, "end": _ts(39)}
    artifact.zone_id = "zone-a"

    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("TRAC-A-01")),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=Path("prophet_rail_traction_load_TRAC-A-01.pkl"),
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.rail_forecast_service.load_rail_traction_prophet_artifact",
            return_value=artifact,
        ) as load_mock,
        patch(
            "app.services.rail_forecast_service.predict_rail_traction_prophet",
            return_value=_prophet_fc("TRAC-A-01"),
        ),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
        patch(
            "app.services.rail_forecast_service.forecast_persistence"
        ) as persist_mock,
    ):
        out = svc.forecast("TRAC-A-01", horizon=timedelta(minutes=3))
        out2 = svc.forecast("TRAC-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PROPHET
    assert out.fallback_used is False
    assert len(out.forecast_points) >= 1
    assert out.forecast_points[0].predicted_traction_load_pct == 58.0
    assert out2.model_id == MODEL_ID_PROPHET
    assert load_mock.call_args.kwargs.get("expected_asset_id") == "TRAC-A-01"
    train_mock.assert_not_called()
    persist_mock.assert_not_called()


def test_missing_artifact_uses_persistence_fallback() -> None:
    svc = _service()
    missing = Path("missing_prophet_TRAC-A-01.pkl")
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("TRAC-A-01")),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.rail_forecast_service.forecast_persistence",
            return_value=_persist_fc("TRAC-A-01"),
        ),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
    ):
        out = svc.forecast("TRAC-A-01", horizon=timedelta(minutes=3))

    assert out.status == "ok"
    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    assert out.fallback_reason is not None
    assert "Prophet" in (out.fallback_reason or "")
    train_mock.assert_not_called()


def test_mismatched_artifact_falls_back_not_silent_prophet() -> None:
    svc = _service()
    path = Path("prophet_rail_traction_load_TRAC-A-01.pkl")
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("TRAC-A-01")),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.rail_forecast_service.load_rail_traction_prophet_artifact",
            side_effect=RailProphetArtifactError("asset mismatch"),
        ),
        patch(
            "app.services.rail_forecast_service.forecast_persistence",
            return_value=_persist_fc(),
        ),
        patch(
            "app.services.rail_forecast_service.predict_rail_traction_prophet"
        ) as predict_mock,
    ):
        out = svc.forecast("TRAC-A-01")

    assert out.model_id == MODEL_ID_PERSISTENCE
    assert out.fallback_used is True
    predict_mock.assert_not_called()


def test_train_writes_when_ready() -> None:
    svc = _service()
    artifact = MagicMock()
    artifact.model_version = MODEL_VERSION_RAIL_PROPHET
    artifact.trained_at = _ts(0)
    artifact.resample_freq = "1min"
    artifact.zone_id = "zone-a"
    artifact.training_window = {"rows": 40}
    artifact.training_metadata = {"validation_metrics": {}}

    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_series("TRAC-A-01")),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=Path("prophet_rail_traction_load_TRAC-A-01.pkl"),
        ),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet",
            return_value=artifact,
        ) as train_mock,
    ):
        out = svc.train("TRAC-A-01")

    assert out.status == "trained"
    assert out.model_version == MODEL_VERSION_RAIL_PROPHET
    assert out.artifact_path == "prophet_rail_traction_load_TRAC-A-01.pkl"
    train_mock.assert_called_once()


def test_forecast_does_not_mutate_health_side_effects() -> None:
    """Service must not write asset health / alerts (no DB mutation helpers called)."""
    svc = _service()
    db = MagicMock()
    svc._db = db
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve(None),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01", sufficient=False)],
        ),
    ):
        svc.forecast("TRAC-A-01")
    assert not db.commit.called
    assert not db.flush.called
    assert not db.add.called


# ---------------------------------------------------------------------------
# API router (mocked service)
# ---------------------------------------------------------------------------


def _api_readiness(
    asset_id: str = "TRAC-A-01", *, sufficient: bool = True
) -> RailForecastReadinessOut:
    return RailForecastReadinessOut(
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
    asset_id: str = "TRAC-A-01",
    *,
    model_id: str = MODEL_ID_PROPHET,
    status: str = "ok",
    fallback_used: bool = False,
) -> RailTractionLoadForecastOut:
    ready = _api_readiness(asset_id, sufficient=status != "insufficient_history")
    points: list[RailForecastPointOut] = []
    if status == "ok":
        points = [
            RailForecastPointOut(
                timestamp=_ts(40),
                horizon="1min",
                predicted_traction_load_pct=58.0
                if model_id == MODEL_ID_PROPHET
                else 55.0,
            )
        ]
    return RailTractionLoadForecastOut(
        asset_id=asset_id,
        zone_id="zone-a",
        model_id=model_id,
        model_name=model_id,
        model_version=(
            MODEL_VERSION_RAIL_PROPHET if model_id == MODEL_ID_PROPHET else None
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


def _patch_service(monkeypatch: pytest.MonkeyPatch, mock_svc: MagicMock) -> None:
    def _factory(_db):  # type: ignore[no-untyped-def]
        return mock_svc

    monkeypatch.setattr("app.api.routers.rail_forecasts.RailForecastService", _factory)


def test_api_routes_exist(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_svc = MagicMock()
    mock_svc.status_all.return_value = RailForecastModelStatusListOut(
        generated_at=_ts(0), assets=[]
    )
    mock_svc.status.return_value = RailForecastModelStatusOut(
        asset_id="TRAC-A-01",
        model_id=MODEL_ID_PROPHET,
        status="train_required",
        artifact_exists=False,
        inference="train_required",
        train_required=True,
        readiness=_api_readiness(),
        expected_model_version=MODEL_VERSION_RAIL_PROPHET,
    )
    mock_svc.readiness.return_value = _api_readiness()
    mock_svc.train.return_value = RailForecastTrainOut(
        asset_id="TRAC-A-01",
        status="trained",
        model_version=MODEL_VERSION_RAIL_PROPHET,
        artifact_path="prophet_rail_traction_load_TRAC-A-01.pkl",
        readiness=_api_readiness(),
    )
    mock_svc.forecast.return_value = _api_forecast(fallback_used=False)
    _patch_service(monkeypatch, mock_svc)

    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/rail/forecast/status")
        assert r.status_code == 200
        assert r.json()["utility_kind"] == "rail"
        r = client.get("/api/predictions/rail/forecast/TRAC-A-01/status")
        assert r.status_code == 200
        r = client.get("/api/predictions/rail/forecast/TRAC-A-01/readiness")
        assert r.status_code == 200
        r = client.post("/api/predictions/rail/forecast/TRAC-A-01/train")
        assert r.status_code == 200
        assert r.json()["status"] == "trained"
        mock_svc.train.reset_mock()
        r = client.get("/api/predictions/rail/forecast/TRAC-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PROPHET
        assert body["fallback_used"] is False
        assert body["forecast_points"][0]["predicted_traction_load_pct"] == 58.0
        # GET forecast must never train.
        mock_svc.train.assert_not_called()
    finally:
        app.dependency_overrides.clear()


def test_api_non_trac_returns_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_svc = MagicMock()
    mock_svc.forecast.side_effect = NotFoundError(
        "Rail traction substation not found: SIG-A-01"
    )
    _patch_service(monkeypatch, mock_svc)
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/rail/forecast/SIG-A-01")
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
    _patch_service(monkeypatch, mock_svc)
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/rail/forecast/TRAC-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == MODEL_ID_PERSISTENCE
        assert body["fallback_used"] is True
        assert body["forecast_points"]
        mock_svc.train.assert_not_called()
    finally:
        app.dependency_overrides.clear()


def test_api_insufficient_history_empty_points(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_svc = MagicMock()
    mock_svc.forecast.return_value = _api_forecast(status="insufficient_history")
    _patch_service(monkeypatch, mock_svc)
    app.dependency_overrides[db_dep] = lambda: MagicMock()
    try:
        r = client.get("/api/predictions/rail/forecast/TRAC-A-01")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "insufficient_history"
        assert body["forecast_points"] == []
    finally:
        app.dependency_overrides.clear()
