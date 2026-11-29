"""Phase U4.13.6 — Rail ML closure smoke (train-when-ready + GET-never-trains).

Skips gracefully when ``prophet`` or ``xgboost`` is not installed
(``pytest.importorskip``). Prefers synthetic readiness / feature frames over
wall-clock 2h simulator waits (Airport/Buildings/Renewables style).

Does not create WorkOrders. Does not mutate rule health.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.core.errors import NotFoundError, ValidationAppError
from app.ml.artifacts import (
    XGBOOST_RAIL_SIGNALLING_PDM_PATH,
    prophet_rail_traction_load_path,
)
from app.ml.rail.baselines import RailBaselineForecast, RailForecastPoint
from app.ml.rail.constants import (
    LABEL_STRATEGY,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RAIL_PROPHET,
    MODEL_VERSION_RAIL_XGBOOST,
    TARGET_METRIC_KEY,
)
from app.ml.rail.dataset import RailTractionDataReadiness
from app.ml.rail.labeling import add_rail_labels, label_distribution
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.rail_forecast_service import RailForecastService
from app.services.rail_predictive_maintenance_service import (
    RailPredictiveMaintenanceService,
)
from app.utilities.rail import health as rail_health

prophet = pytest.importorskip("prophet")  # noqa: F841
xgboost = pytest.importorskip("xgboost")  # noqa: F841

from app.ml.rail.prophet_model import (  # noqa: E402
    predict_rail_traction_prophet,
    train_rail_traction_prophet,
)
from app.ml.rail.xgboost_model import (  # noqa: E402
    predict_rail_xgboost,
    train_rail_xgboost,
)


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "TRAC-A-01",
    *,
    sufficient: bool = True,
) -> RailTractionDataReadiness:
    return RailTractionDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        first_observed_at=_ts(0),
        last_observed_at=_ts(30),
        raw_reading_count=1000 if sufficient else 20,
        resampled_observation_count=180 if sufficient else 6,
        missing_data_pct=2.0 if sufficient else 95.0,
        sampling_interval="1min",
        sufficient_history=sufficient,
        observed_span_seconds=10800.0 if sufficient else 8800.0,
        readiness_threshold_seconds=7200.0,
        explanation="closure fixture ready" if sufficient else "short span",
    )


def _traction_series(asset_id: str = "TRAC-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [62.0 + (i % 5) * 0.5 for i in range(n)],
            "asset_id": asset_id,
        }
    )


def _mock_resolve_trac():
    substations = {
        "TRAC-A-01",
        "TRAC-B-01",
        "TRAC-C-01",
        "TRAC-D-01",
    }

    def _resolve(db, *, zone_id=None, asset_id=None):  # type: ignore[no-untyped-def]
        if asset_id is None:
            return sorted(substations)
        if asset_id in substations:
            return [asset_id]
        return []

    return _resolve


def _mock_resolve_sig():
    cabins = {
        "SIG-A-01",
        "SIG-B-01",
        "SIG-C-01",
        "SIG-D-01",
    }

    def _resolve(db, *, zone_id=None, asset_id=None):  # type: ignore[no-untyped-def]
        if asset_id is None:
            return sorted(cabins)
        if asset_id in cabins:
            return [asset_id]
        return []

    return _resolve


def _pdm_feature_row(
    *,
    asset_id: str = "SIG-A-01",
    power: float = 11.8,
    signal_ok: float = 1.0,
    interlocking_ok: float = 1.0,
    nominal_power: float = 12.0,
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    power_dev = abs(power - nominal_power) / max(nominal_power, 1e-6)
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "rail",
        "zone": zone,
        "criticality": "high",
        "asset_type": "signalling_cabin",
        "nominal_power_draw_kw": nominal_power,
        "power_draw_kw": power,
        "signal_ok": signal_ok,
        "interlocking_ok": interlocking_ok,
        "power_draw_rolling_mean": power,
        "power_draw_rolling_std": 0.0,
        "power_draw_slope": 0.0,
        "power_deviation_frac": power_dev,
        "generated_at": (t or datetime.now(timezone.utc)).isoformat(),
        "model_version": MODEL_VERSION_RAIL_XGBOOST,
    }


def _persist_fc(asset_id: str = "TRAC-A-01") -> RailBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RailForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_traction_load_pct=62.0,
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


def _prophet_fc(asset_id: str = "TRAC-A-01") -> RailBaselineForecast:
    origin = _ts(39)
    points = tuple(
        RailForecastPoint(
            asset_id=asset_id,
            timestamp=origin + timedelta(minutes=k),
            horizon=f"{k}min",
            predicted_traction_load_pct=65.0,
            model_id=MODEL_ID_PROPHET,
            predicted_lower=55.0,
            predicted_upper=75.0,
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


# ---------------------------------------------------------------------------
# Forecast: train-when-ready → Prophet GET; cold Persistence; GET never trains
# ---------------------------------------------------------------------------


def test_forecast_train_writes_artifact_then_get_uses_prophet_without_retrain(
    tmp_path: Path,
) -> None:
    """Synthesize readiness + series → real Prophet train → GET uses artifact, never retrains."""
    asset_id = "TRAC-A-01"
    series = _traction_series(asset_id, n=48)
    readiness = _ready_report(asset_id)
    artifact_path = tmp_path / f"prophet_rail_traction_load_{asset_id}.pkl"

    artifact = train_rail_traction_prophet(
        series,
        asset_id=asset_id,
        readiness=readiness,
        require_readiness=True,
        resample_freq="1min",
        zone_id="zone-a",
        artifact_path=artifact_path,
    )
    assert artifact_path.exists()
    assert artifact.model_version == MODEL_VERSION_RAIL_PROPHET
    assert artifact.asset_id == asset_id

    fc = predict_rail_traction_prophet(
        artifact, horizon=timedelta(minutes=5), interval="1min"
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
    assert len(fc.points) >= 1

    # Service GET path: Prophet available → no train call (second GET also cold).
    svc = RailForecastService(MagicMock())
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve_trac(),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[readiness],
        ),
        patch.object(svc._datasets, "build", return_value=series),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=artifact_path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.rail_forecast_service.load_rail_traction_prophet_artifact",
            return_value=artifact,
        ),
        patch(
            "app.services.rail_forecast_service.predict_rail_traction_prophet",
            return_value=_prophet_fc(asset_id),
        ),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
        patch(
            "app.services.rail_forecast_service.forecast_persistence"
        ) as persist_mock,
    ):
        out1 = svc.forecast(asset_id, horizon=timedelta(minutes=3))
        out2 = svc.forecast(asset_id, horizon=timedelta(minutes=3))

    assert out1.status == "ok"
    assert out1.model_id == MODEL_ID_PROPHET
    assert out1.fallback_used is False
    assert out2.model_id == MODEL_ID_PROPHET
    assert out2.fallback_used is False
    train_mock.assert_not_called()
    persist_mock.assert_not_called()


def test_forecast_cold_path_persistence_and_train_required_status() -> None:
    svc = RailForecastService(MagicMock())
    missing = Path("missing_prophet_TRAC-A-01.pkl")
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve_trac(),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_traction_series("TRAC-A-01")),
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
        status = svc.status("TRAC-A-01")
        forecast = svc.forecast("TRAC-A-01", horizon=timedelta(minutes=3))

    assert status.train_required is True
    assert status.status == "train_required"
    assert forecast.model_id == MODEL_ID_PERSISTENCE
    assert forecast.fallback_used is True
    train_mock.assert_not_called()


def test_forecast_rejects_non_trac_assets() -> None:
    svc = RailForecastService(MagicMock())
    with patch(
        "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
        return_value=[],
    ):
        for aid in ("SIG-A-01", "SID-A-01"):
            with pytest.raises(NotFoundError, match=aid):
                svc.forecast(aid)
            with pytest.raises(NotFoundError, match=aid):
                svc.train(aid)


# ---------------------------------------------------------------------------
# PdM: train shared artifact → status available → SIG-only predictions
# ---------------------------------------------------------------------------


def test_pdm_train_shared_artifact_and_predict_sig_only(tmp_path: Path) -> None:
    labelled = add_rail_labels(
        pd.DataFrame(
            [
                *[
                    _pdm_feature_row(
                        asset_id="SIG-A-01",
                        power=11.9,
                        signal_ok=1.0,
                        interlocking_ok=1.0,
                        t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                    )
                    for i in range(15)
                ],
                *[
                    _pdm_feature_row(
                        asset_id="SIG-D-01",
                        power=12.0 * (1.0 + rail_health.POWER_REL_CRITICAL + 0.1),
                        signal_ok=0.0,  # < DISCRETE_OFFLINE
                        interlocking_ok=0.0,
                        zone="zone-d",
                        t=datetime(2026, 11, 3, 11, i, tzinfo=timezone.utc),
                    )
                    for i in range(15)
                ],
            ]
        )
    )
    dist = label_distribution(labelled)
    assert dist["normal"] >= 6
    assert dist["maintenance_risk"] >= 6
    assert set(labelled["asset_id"].unique()) <= {"SIG-A-01", "SIG-D-01"}

    artifact_path = tmp_path / "xgboost_rail_signalling_pdm.pkl"
    artifact = train_rail_xgboost(labelled, artifact_path=artifact_path)
    assert artifact_path.exists()
    assert artifact_path.name == XGBOOST_RAIL_SIGNALLING_PDM_PATH.name
    assert artifact.model_version == MODEL_VERSION_RAIL_XGBOOST
    assert artifact.training_metadata.get("label_strategy") == LABEL_STRATEGY

    latest = labelled.groupby("asset_id", as_index=False).tail(1)
    probs, _contribs = predict_rail_xgboost(artifact, latest)
    assert len(probs) == len(latest)
    assert all(0.0 <= float(p) <= 1.0 for p in probs)

    svc = RailPredictiveMaintenanceService(MagicMock())
    with patch(
        "app.services.rail_predictive_maintenance_service.load_artifact",
        return_value=artifact,
    ):
        status = svc.status()
    assert status["artifact_exists"] is True
    assert status["inference"] == "available"
    assert status["expected_model_version"] == MODEL_VERSION_RAIL_XGBOOST
    assert status["artifact_path"] == XGBOOST_RAIL_SIGNALLING_PDM_PATH.name


def test_pdm_rejects_non_sig_predict() -> None:
    from app.db.seed import seed_all
    from app.db.session import SessionLocal

    seed_all()
    db = SessionLocal()
    try:
        svc = RailPredictiveMaintenanceService(db)
        for aid in ("TRAC-A-01", "SID-A-01"):
            with pytest.raises(ValidationAppError, match="signalling_cabin"):
                svc.predict_asset(aid)
    finally:
        db.close()


def test_pdm_get_predict_does_not_train() -> None:
    svc = RailPredictiveMaintenanceService(MagicMock())
    with patch.object(svc, "train") as train_mock:
        with patch(
            "app.services.rail_predictive_maintenance_service.load_artifact",
            return_value=None,
        ):
            svc._artifact = None
            with pytest.raises(ValidationAppError, match="not trained"):
                svc.predict_all()
        train_mock.assert_not_called()


# ---------------------------------------------------------------------------
# OI bridge
# ---------------------------------------------------------------------------


def test_oi_model_draft_when_elevated_risk_and_absent_without_artifact() -> None:
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)
    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [
            {
                "asset_id": "SIG-D-01",
                "asset_name": "Zone D Signalling Cabin",
                "affected_zone": "zone-d",
                "maintenance_risk": 0.82,
                "risk_level": "high",
                "model_version": MODEL_VERSION_RAIL_XGBOOST,
                "model_certainty": 0.82,
                "assessment_kind": "predictive_maintenance_model",
                "top_contributing_features": [
                    {"feature": "signal_ok", "contribution": 0.2}
                ],
                "feature_evidence": {
                    "signal_ok": 0.0,
                    "interlocking_ok": 0.0,
                    "power_draw_kw": 28.0,
                    "power_deviation_frac": 0.35,
                },
            }
        ],
    )
    assert len(drafts) == 1
    assert drafts[0].rule_code == "rail_xgboost_maintenance_risk"
    assert "human-initiated" in drafts[0].recommendation.lower()
    assert (
        _infer_recommendation_source("rail_xgboost_maintenance_risk") == "maintenance"
    )
    assert _infer_recommendation_source("rail_signal_offline") == "telemetry"

    low = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [
            {
                "asset_id": "SIG-A-01",
                "maintenance_risk": 0.22,
                "risk_level": "low",
                "model_version": MODEL_VERSION_RAIL_XGBOOST,
            }
        ],
    )
    assert low == []

    # Pipeline without artifact → no xgboost code; telemetry draft survives.
    db = MagicMock()
    svc = RecommendationService(db)
    rule_draft = MagicMock()
    rule_draft.rule_code = "rail_signal_offline"
    rule_draft.priority = "critical"
    rule_draft.severity = "critical"
    rule_draft.title = "Signal offline"
    rule_draft.description = "Rule telemetry"
    rule_draft.affected_asset = "SIG-A-01"
    rule_draft.affected_zone = "zone-a"
    rule_draft.recommendation = "Inspect"
    rule_draft.estimated_business_impact = "Risk"
    rule_draft.confidence = 0.9
    rule_draft.context = None

    with (
        patch.object(svc._intel, "generate", return_value=[rule_draft]),
        patch(
            "app.services.predictive_maintenance_service.PredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.power_predictive_maintenance_service.PowerPredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.gas_predictive_maintenance_service.GasPredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.buildings_predictive_maintenance_service.BuildingsPredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.renewables_predictive_maintenance_service.RenewablesPredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.airport_predictive_maintenance_service.AirportPredictiveMaintenanceService.predict_all",
            return_value=[],
        ),
        patch(
            "app.services.rail_predictive_maintenance_service.RailPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError(
                "Rail signalling-cabin XGBoost model not trained"
            ),
        ),
        patch.object(svc._intel, "weather_impact_rules", return_value=[]),
        patch.object(svc._intel, "environment_impact_rules", return_value=[]),
        patch.object(svc._intel, "resilience_rules", return_value=[]),
        patch.object(svc._intel, "cross_utility_dependency_rules", return_value=[]),
        patch.object(svc._scenario_repo, "get_or_create") as scenario_mock,
    ):
        state = MagicMock()
        state.scenario_key = "normal"
        state.intensity = 0.0
        state.zone_scenarios = {}
        scenario_mock.return_value = state
        out = svc.list_recommendations()

    codes = [r.rule_code for r in out]
    assert "rail_signal_offline" in codes
    assert "rail_xgboost_maintenance_risk" not in codes


def test_oi_pipeline_no_auto_work_order() -> None:
    import inspect

    import app.services.recommendation_service as rec_mod

    src = inspect.getsource(rec_mod.RecommendationService._drafts)
    assert "WorkOrder" not in src
    assert "work_order" not in src.lower()
    assert "RailPredictiveMaintenanceService" in src


# ---------------------------------------------------------------------------
# Health invariant — ML does not rewrite rule condition / asset health
# ---------------------------------------------------------------------------


def test_ml_predict_does_not_mutate_rule_health() -> None:
    metrics = {
        "power_draw_kw": 11.8,
        "signal_ok": 1.0,
        "interlocking_ok": 1.0,
    }
    nominals = {
        "nominal_power_draw_kw": 12.0,
    }
    before = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics=metrics,
        nominals=nominals,
    )

    db = MagicMock()
    # Forecast path — no commit/flush.
    fsvc = RailForecastService(db)
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            side_effect=_mock_resolve_trac(),
        ),
        patch.object(
            fsvc._datasets,
            "readiness_report",
            return_value=[_ready_report("TRAC-A-01", sufficient=False)],
        ),
    ):
        fsvc.forecast("TRAC-A-01")
    assert not db.commit.called
    assert not db.flush.called

    # PdM path — mocked predict does not touch health.
    psvc = RailPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_RAIL_XGBOOST
    fake_artifact.feature_names = [
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
        "power_deviation_frac",
        "criticality_high",
    ]
    with (
        patch.object(psvc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            psvc,
            "prepare_features",
            return_value=pd.DataFrame([_pdm_feature_row()]),
        ),
        patch(
            "app.services.rail_predictive_maintenance_service.predict_rail_xgboost",
            return_value=([0.3], [[0.01, 0.02, 0.03, 0.04, 0.05]]),
        ),
    ):
        preds = psvc.predict_all()
        assert preds

    after = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics=metrics,
        nominals=nominals,
    )
    assert after.condition == before.condition
    assert after.health_score == before.health_score
    assert after.assessment_kind == "rule_based_condition_assessment"


def test_artifact_path_templates_frozen() -> None:
    path = prophet_rail_traction_load_path("TRAC-B-01")
    assert path.name == "prophet_rail_traction_load_TRAC-B-01.pkl"
    assert XGBOOST_RAIL_SIGNALLING_PDM_PATH.name == (
        "xgboost_rail_signalling_pdm.pkl"
    )
    assert "{asset_id}" not in XGBOOST_RAIL_SIGNALLING_PDM_PATH.name
