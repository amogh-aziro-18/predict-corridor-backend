"""Phase U2.13.6 — Renewables ML closure smoke (train-when-ready + GET-never-trains).

Skips gracefully when ``prophet`` or ``xgboost`` is not installed
(``pytest.importorskip``). Prefers synthetic readiness / feature frames over
wall-clock 2h simulator waits (Buildings/Road style).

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
    XGBOOST_RENEWABLES_INVERTER_PDM_PATH,
    prophet_renewables_active_power_path,
)
from app.ml.renewables.baselines import RenewablesBaselineForecast, RenewablesForecastPoint
from app.ml.renewables.constants import (
    LABEL_STRATEGY,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RENEWABLES_PROPHET,
    MODEL_VERSION_RENEWABLES_XGBOOST,
    TARGET_METRIC_KEY,
)
from app.ml.renewables.dataset import RenewablesGenerationDataReadiness
from app.ml.renewables.labeling import add_renewables_labels, label_distribution
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.renewables_forecast_service import RenewablesForecastService
from app.services.renewables_predictive_maintenance_service import (
    RenewablesPredictiveMaintenanceService,
)
from app.utilities.renewables import health as renewables_health

prophet = pytest.importorskip("prophet")  # noqa: F841
xgboost = pytest.importorskip("xgboost")  # noqa: F841

from app.ml.renewables.prophet_model import (  # noqa: E402
    predict_renewables_active_power_prophet,
    train_renewables_active_power_prophet,
)
from app.ml.renewables.xgboost_model import (  # noqa: E402
    predict_renewables_xgboost,
    train_renewables_xgboost,
)


def _ts(minute: int = 0) -> datetime:
    return datetime(2026, 11, 3, 10, minute, tzinfo=timezone.utc)


def _ready_report(
    asset_id: str = "SOL-A-01",
    *,
    sufficient: bool = True,
    asset_type: str = "solar_array",
) -> RenewablesGenerationDataReadiness:
    return RenewablesGenerationDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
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
        explanation="closure fixture ready" if sufficient else "short span",
    )


def _power_series(asset_id: str = "SOL-A-01", n: int = 40) -> pd.DataFrame:
    index = pd.date_range(start=_ts(0), periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [180.0 + (i % 5) * 0.5 for i in range(n)],
            "asset_id": asset_id,
        }
    )


def _mock_resolve():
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


def _pdm_feature_row(
    *,
    asset_id: str = "INV-A-01",
    power: float = 720.0,
    efficiency: float = 95.8,
    online: float = 1.0,
    nominal_power: float = 750.0,
    nominal_eff: float = 96.0,
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    shortfall = max(0.0, (nominal_power - power) / max(nominal_power, 1e-6))
    drop = max(0.0, nominal_eff - efficiency)
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "renewables",
        "zone": zone,
        "criticality": "high",
        "asset_type": "inverter_station",
        "nominal_active_power_kw": nominal_power,
        "nominal_inverter_efficiency_pct": nominal_eff,
        "active_power_kw": power,
        "inverter_efficiency_pct": efficiency,
        "inverter_online": online,
        "active_power_rolling_mean": power,
        "active_power_rolling_std": 0.0,
        "active_power_slope": 0.0,
        "power_shortfall_frac": shortfall,
        "efficiency_rolling_mean": efficiency,
        "efficiency_rolling_std": 0.0,
        "efficiency_slope": 0.0,
        "efficiency_drop_pp": drop,
        "generated_at": (t or datetime.now(timezone.utc)).isoformat(),
        "model_version": MODEL_VERSION_RENEWABLES_XGBOOST,
    }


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


# ---------------------------------------------------------------------------
# Forecast: train-when-ready → Prophet GET; cold Persistence; GET never trains
# ---------------------------------------------------------------------------


def test_forecast_train_writes_artifact_then_get_uses_prophet_without_retrain(
    tmp_path: Path,
) -> None:
    """Synthesize readiness + series → real Prophet train → GET uses artifact, never retrains."""
    asset_id = "SOL-A-01"
    series = _power_series(asset_id, n=48)
    readiness = _ready_report(asset_id)
    artifact_path = tmp_path / f"prophet_renewables_active_power_{asset_id}.pkl"

    artifact = train_renewables_active_power_prophet(
        series,
        asset_id=asset_id,
        readiness=readiness,
        require_readiness=True,
        resample_freq="1min",
        zone_id="zone-a",
        artifact_path=artifact_path,
    )
    assert artifact_path.exists()
    assert artifact.model_version == MODEL_VERSION_RENEWABLES_PROPHET
    assert artifact.asset_id == asset_id

    fc = predict_renewables_active_power_prophet(
        artifact, horizon=timedelta(minutes=5), interval="1min"
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
    assert len(fc.points) >= 1

    # Service GET path: Prophet available → no train call (second GET also cold).
    svc = RenewablesForecastService(MagicMock())
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[readiness],
        ),
        patch.object(svc._datasets, "build", return_value=series),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=artifact_path,
        ),
        patch.object(Path, "exists", return_value=True),
        patch(
            "app.services.renewables_forecast_service.load_renewables_active_power_prophet_artifact",
            return_value=artifact,
        ),
        patch(
            "app.services.renewables_forecast_service.predict_renewables_active_power_prophet",
            return_value=_prophet_fc(asset_id),
        ),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
        patch(
            "app.services.renewables_forecast_service.forecast_persistence"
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
    svc = RenewablesForecastService(MagicMock())
    missing = Path("missing_prophet_SOL-A-01.pkl")
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(),
        ),
        patch.object(
            svc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01")],
        ),
        patch.object(svc._datasets, "build", return_value=_power_series("SOL-A-01")),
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
        status = svc.status("SOL-A-01")
        forecast = svc.forecast("SOL-A-01", horizon=timedelta(minutes=3))

    assert status.train_required is True
    assert status.status == "train_required"
    assert forecast.model_id == MODEL_ID_PERSISTENCE
    assert forecast.fallback_used is True
    train_mock.assert_not_called()


def test_forecast_rejects_inv_asset() -> None:
    svc = RenewablesForecastService(MagicMock())
    with patch(
        "app.services.renewables_forecast_service.resolve_generation_asset_ids",
        return_value=[],
    ):
        with pytest.raises(NotFoundError, match="INV-A-01"):
            svc.forecast("INV-A-01")
        with pytest.raises(NotFoundError, match="INV-A-01"):
            svc.train("INV-A-01")


# ---------------------------------------------------------------------------
# PdM: train shared artifact → status available → INV-only predictions
# ---------------------------------------------------------------------------


def test_pdm_train_shared_artifact_and_predict_inv_only(tmp_path: Path) -> None:
    labelled = add_renewables_labels(
        pd.DataFrame(
            [
                *[
                    _pdm_feature_row(
                        asset_id="INV-A-01",
                        power=720.0,
                        efficiency=95.8,
                        t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                    )
                    for i in range(15)
                ],
                *[
                    _pdm_feature_row(
                        asset_id="INV-D-01",
                        power=150.0,
                        efficiency=75.0,
                        online=0.0,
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
    assert set(labelled["asset_id"].unique()) <= {"INV-A-01", "INV-D-01"}

    artifact_path = tmp_path / "xgboost_renewables_inverter_pdm.pkl"
    artifact = train_renewables_xgboost(labelled, artifact_path=artifact_path)
    assert artifact_path.exists()
    assert artifact_path.name == XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name
    assert artifact.model_version == MODEL_VERSION_RENEWABLES_XGBOOST
    assert artifact.training_metadata.get("label_strategy") == LABEL_STRATEGY

    latest = labelled.groupby("asset_id", as_index=False).tail(1)
    probs, _contribs = predict_renewables_xgboost(artifact, latest)
    assert len(probs) == len(latest)
    assert all(0.0 <= float(p) <= 1.0 for p in probs)

    svc = RenewablesPredictiveMaintenanceService(MagicMock())
    with patch(
        "app.services.renewables_predictive_maintenance_service.load_artifact",
        return_value=artifact,
    ):
        status = svc.status()
    assert status["artifact_exists"] is True
    assert status["inference"] == "available"
    assert status["expected_model_version"] == MODEL_VERSION_RENEWABLES_XGBOOST
    assert status["artifact_path"] == XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name


def test_pdm_rejects_sol_wt_predict() -> None:
    from app.db.seed import seed_all
    from app.db.session import SessionLocal

    seed_all()
    db = SessionLocal()
    try:
        svc = RenewablesPredictiveMaintenanceService(db)
        with pytest.raises(ValidationAppError, match="inverter_station"):
            svc.predict_asset("SOL-A-01")
        with pytest.raises(ValidationAppError, match="inverter_station"):
            svc.predict_asset("WT-A-01")
    finally:
        db.close()


def test_pdm_get_predict_does_not_train() -> None:
    svc = RenewablesPredictiveMaintenanceService(MagicMock())
    with patch.object(svc, "train") as train_mock:
        with patch(
            "app.services.renewables_predictive_maintenance_service.load_artifact",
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
    drafts = OperationalIntelligenceService.renewables_maintenance_prediction_rules(
        intel,
        [
            {
                "asset_id": "INV-D-01",
                "asset_name": "Zone D Inverter",
                "affected_zone": "zone-d",
                "maintenance_risk": 0.82,
                "risk_level": "high",
                "model_version": MODEL_VERSION_RENEWABLES_XGBOOST,
                "model_certainty": 0.82,
                "assessment_kind": "predictive_maintenance_model",
                "top_contributing_features": [
                    {"feature": "inverter_efficiency_pct", "contribution": 0.2}
                ],
                "feature_evidence": {
                    "active_power_kw": 180.0,
                    "inverter_efficiency_pct": 80.0,
                    "inverter_online": 0.0,
                },
            }
        ],
    )
    assert len(drafts) == 1
    assert drafts[0].rule_code == "renewables_xgboost_maintenance_risk"
    assert "human-initiated" in drafts[0].recommendation.lower()
    assert (
        _infer_recommendation_source("renewables_xgboost_maintenance_risk")
        == "maintenance"
    )
    assert _infer_recommendation_source("renewables_inverter_offline") == "telemetry"

    # Pipeline without artifact → no xgboost code; telemetry draft survives.
    db = MagicMock()
    svc = RecommendationService(db)
    rule_draft = MagicMock()
    rule_draft.rule_code = "renewables_inverter_offline"
    rule_draft.priority = "critical"
    rule_draft.severity = "critical"
    rule_draft.title = "Inverter offline"
    rule_draft.description = "Rule telemetry"
    rule_draft.affected_asset = "INV-A-01"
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
            side_effect=ValidationAppError("Renewables inverter XGBoost model not trained"),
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
    assert "renewables_inverter_offline" in codes
    assert "renewables_xgboost_maintenance_risk" not in codes


def test_oi_pipeline_no_auto_work_order() -> None:
    import inspect

    import app.services.recommendation_service as rec_mod

    src = inspect.getsource(rec_mod.RecommendationService._drafts)
    assert "WorkOrder" not in src
    assert "work_order" not in src.lower()


# ---------------------------------------------------------------------------
# Health invariant — ML does not rewrite rule condition / asset health
# ---------------------------------------------------------------------------


def test_ml_predict_does_not_mutate_rule_health() -> None:
    metrics = {
        "active_power_kw": 700.0,
        "inverter_efficiency_pct": 95.5,
        "inverter_online": 1.0,
    }
    nominals = {
        "nominal_active_power_kw": 750.0,
        "nominal_inverter_efficiency_pct": 96.0,
    }
    before = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics=metrics,
        nominals=nominals,
    )

    db = MagicMock()
    # Forecast path — no commit/flush.
    fsvc = RenewablesForecastService(db)
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            side_effect=_mock_resolve(),
        ),
        patch.object(
            fsvc._datasets,
            "readiness_report",
            return_value=[_ready_report("SOL-A-01", sufficient=False)],
        ),
    ):
        fsvc.forecast("SOL-A-01")
    assert not db.commit.called
    assert not db.flush.called

    # PdM path — mocked predict does not touch health.
    psvc = RenewablesPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_RENEWABLES_XGBOOST
    fake_artifact.feature_names = ["active_power_kw", "criticality_high"]
    with (
        patch.object(psvc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            psvc,
            "prepare_features",
            return_value=pd.DataFrame([_pdm_feature_row()]),
        ),
        patch(
            "app.services.renewables_predictive_maintenance_service.predict_renewables_xgboost",
            return_value=([0.3], [[0.01, 0.02]]),
        ),
    ):
        preds = psvc.predict_all()
        assert preds

    after = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics=metrics,
        nominals=nominals,
    )
    assert after.condition == before.condition
    assert after.health_score == before.health_score
    assert after.assessment_kind == "rule_based_condition_assessment"


def test_artifact_path_templates_frozen() -> None:
    path = prophet_renewables_active_power_path("WT-B-01")
    assert path.name == "prophet_renewables_active_power_WT-B-01.pkl"
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name == (
        "xgboost_renewables_inverter_pdm.pkl"
    )
    assert "{asset_id}" not in XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name
