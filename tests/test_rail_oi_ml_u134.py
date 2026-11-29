"""U4.13.4 — Rail OI model-backed PdM recommendation drafts."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.core.errors import ValidationAppError
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)


def _prediction(
    *,
    asset_id: str = "SIG-A-01",
    risk: float = 0.82,
    risk_level: str = "high",
) -> dict:
    return {
        "asset_id": asset_id,
        "asset_name": f"Zone {asset_id[4]} Signalling Cabin",
        "affected_zone": "zone-a" if "A" in asset_id else "zone-b",
        "maintenance_risk": risk,
        "risk_level": risk_level,
        "model_version": "rail_signalling_pdm_xgboost_v1",
        "model_certainty": 0.5 + abs(risk - 0.5),
        "assessment_kind": "predictive_maintenance_model",
        "top_contributing_features": [
            {"feature": "signal_ok", "contribution": 0.25},
            {"feature": "interlocking_ok", "contribution": 0.18},
            {"feature": "power_deviation_frac", "contribution": 0.12},
        ],
        "feature_evidence": {
            "signal_ok": 0.0,
            "interlocking_ok": 0.0,
            "power_draw_kw": 42.0,
            "power_deviation_frac": 0.35,
        },
    }


def test_rail_ml_recommendation_drafts_from_high_risk() -> None:
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)
    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [_prediction(risk=0.82, risk_level="high")],
    )
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.rule_code == "rail_xgboost_maintenance_risk"
    assert draft.priority == "high"
    assert draft.severity == "high"
    assert draft.confidence == pytest.approx(0.82)
    assert draft.affected_asset == "SIG-A-01"
    assert "Predictive maintenance model" in draft.description
    assert "assessment_kind=predictive_maintenance_model" in draft.description
    assert "distance from 0.5" in draft.description
    assert "not certified RUL" in draft.description
    assert "signal_ok" in draft.description
    assert "interlocking_ok" in draft.description
    assert "power_draw_kw" in draft.description
    assert "Schedule signalling" in draft.recommendation
    assert "human-initiated" in draft.recommendation.lower()
    assert "live" in draft.recommendation.lower() and "health" in draft.recommendation.lower()
    # Distinct from rule telemetry codes.
    assert draft.rule_code != "rail_signal_offline"
    assert draft.rule_code != "rail_power_draw_critical"
    assert not draft.rule_code.startswith("rail_power_draw_")


def test_rail_ml_low_risk_skipped() -> None:
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)
    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [
            _prediction(asset_id="SIG-A-01", risk=0.22, risk_level="low"),
            _prediction(asset_id="SIG-B-01", risk=0.39, risk_level="low"),
        ],
    )
    assert drafts == []


def test_rail_ml_critical_maps_priority() -> None:
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)
    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [_prediction(risk=0.91, risk_level="critical")],
    )
    assert drafts[0].priority == "critical"
    assert drafts[0].severity == "critical"


def test_rail_recommendation_source_inference() -> None:
    assert (
        _infer_recommendation_source("rail_xgboost_maintenance_risk") == "maintenance"
    )
    assert _infer_recommendation_source("rail_signal_offline") == "telemetry"
    assert _infer_recommendation_source("rail_power_draw_critical") == "telemetry"
    assert _infer_recommendation_source("rail_interlocking_offline") == "telemetry"
    # Peer utilities unchanged.
    assert (
        _infer_recommendation_source("airport_xgboost_maintenance_risk")
        == "maintenance"
    )
    assert _infer_recommendation_source("airport_fuel_system_offline") == "telemetry"


def test_recommendation_pipeline_no_artifact_no_crash() -> None:
    """Missing PdM artifact → empty model drafts; rule pipeline still runs."""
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
    rule_draft.recommendation = "Inspect signalling cabin"
    rule_draft.estimated_business_impact = "Signalling risk"
    rule_draft.confidence = 0.9
    rule_draft.context = None

    with (
        patch.object(svc._intel, "generate", return_value=[rule_draft]),
        patch(
            "app.services.predictive_maintenance_service.PredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError("water not trained"),
        ),
        patch(
            "app.services.power_predictive_maintenance_service.PowerPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError("power not trained"),
        ),
        patch(
            "app.services.gas_predictive_maintenance_service.GasPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError("gas not trained"),
        ),
        patch(
            "app.services.buildings_predictive_maintenance_service.BuildingsPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError("Buildings HVAC XGBoost model not trained"),
        ),
        patch(
            "app.services.renewables_predictive_maintenance_service.RenewablesPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError(
                "Renewables inverter XGBoost model not trained"
            ),
        ),
        patch(
            "app.services.airport_predictive_maintenance_service.AirportPredictiveMaintenanceService.predict_all",
            side_effect=ValidationAppError(
                "Airport fuel-farm XGBoost model not trained"
            ),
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
    offline = next(r for r in out if r.rule_code == "rail_signal_offline")
    assert offline.source == "telemetry"


def test_recommendation_pipeline_includes_model_draft_when_predictions() -> None:
    db = MagicMock()
    svc = RecommendationService(db)

    with (
        patch.object(svc._intel, "generate", return_value=[]),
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
            return_value=[_prediction(risk=0.78, risk_level="high")],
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

    assert len(out) == 1
    assert out[0].rule_code == "rail_xgboost_maintenance_risk"
    assert out[0].source == "maintenance"
    assert out[0].affected_asset == "SIG-A-01"
    assert 0.0 <= out[0].confidence <= 1.0
    assert out[0].rule_code != "rail_signal_offline"


def test_recommendation_pipeline_still_no_auto_work_order() -> None:
    """PdM drafts must not create WorkOrders — human-initiated only."""
    import inspect

    import app.services.recommendation_service as rec_mod

    src = inspect.getsource(rec_mod.RecommendationService._drafts)
    assert "WorkOrder" not in src
    assert "work_order" not in src.lower()
    assert "train(" not in src.lower()

    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)
    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [_prediction(risk=0.88, risk_level="critical")],
    )
    assert drafts
    assert "human-initiated" in drafts[0].recommendation.lower()

    draft_id = OperationalIntelligenceService.stable_id(
        drafts[0].rule_code, drafts[0].affected_asset
    )
    assert draft_id == OperationalIntelligenceService.stable_id(
        "rail_xgboost_maintenance_risk", "SIG-A-01"
    )
