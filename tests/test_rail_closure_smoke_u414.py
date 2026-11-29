"""Phase U4.14 — Rail corridor closure smoke (ops U4.1–12 + ML U4.13).

End-to-end ladder check after ``seed_all()``. No new product features.
Prophet optional train leg uses ``importorskip``; cold-path honesty runs without
that dep.

Runtime stays short: mixed sim ticks (not wall-clock 2h readiness waits).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.errors import ValidationAppError
from app.db.seed import seed_all
from app.db.seed.technicians_catalog import RAIL_TECHNICIAN_IDS
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset, Sensor, Utility, WorkOrder
from app.main import app
from app.ml.rail.constants import MODEL_ID_PERSISTENCE, MODEL_ID_PROPHET
from app.ml.rail.dataset import RailTractionDataReadiness
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.rail_forecast_service import RailForecastService
from app.services.rail_predictive_maintenance_service import (
    RailPredictiveMaintenanceService,
)
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.resilience_diagnostic_service import ResilienceDiagnosticService
from app.simulator.rail.asset_simulator import RailAssetSimulator
from app.simulator.rail.scenarios import RailScenarioMode
from app.utilities.rail.seed_catalog import RAIL_ASSET_IDS, RAIL_UTILITY

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "rail" / "health.py"
)

_CORRIDOR_KINDS = {
    "water",
    "power",
    "gas",
    "communications",
    "road",
    "buildings",
    "renewables",
    "airport",
    "rail",
}

_EXPECTED_SENSORS = 36  # 4 zones × (3+4+2)
_EXPECTED_TICK_POINTS = 36


def _client() -> TestClient:
    return TestClient(app)


def _mixed_ticks(*, ticks: int = 4, seed: int = 14) -> None:
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db,
            seed=seed,
            mode=RailScenarioMode.MIXED,
            weather_enabled=False,
        )
        for _ in range(ticks):
            assert sim.persist_tick() == _EXPECTED_TICK_POINTS
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Primary corridor ops + ML honesty flow
# ---------------------------------------------------------------------------


def test_u414_rail_corridor_ops_and_ml_smoke() -> None:
    """Seed → mixed sim → dashboard/GIS/deps/resilience/twin/techs + ML cold honesty."""
    counts = seed_all()
    assert counts["utilities"] == 9
    assert RAIL_UTILITY["id"] == "util-rail-01"

    db = SessionLocal()
    try:
        util = db.get(Utility, "util-rail-01")
        assert util is not None
        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        assert len(assets) == 12
        assert {a.id for a in assets} == set(RAIL_ASSET_IDS)
        assert {a.zone_id for a in assets} == {
            "zone-a",
            "zone-b",
            "zone-c",
            "zone-d",
        }
        assert {a.type for a in assets} == {
            "signalling_cabin",
            "traction_substation",
            "freight_siding",
        }
        sensor_total = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "rail")
            .count()
        )
        assert sensor_total == _EXPECTED_SENSORS
    finally:
        db.close()

    before_wo = SessionLocal()
    try:
        wo_before = before_wo.query(WorkOrder).count()
    finally:
        before_wo.close()

    _mixed_ticks(ticks=4)

    # Rule condition/health should exist after sim ticks (profile updated).
    db = SessionLocal()
    try:
        sample = db.get(Asset, "SIG-A-01")
        assert sample is not None
        assert sample.utility_kind == "rail"
        profile = dict(sample.profile or {})
        assert profile.get("condition") in {
            "healthy",
            "warning",
            "high_risk",
            "critical",
            "unavailable",
        }
        assert isinstance(float(sample.health), float)
    finally:
        db.close()

    client = _client()

    # Dashboard + corridor (9 utilities including rail).
    dash = client.get("/api/dashboard/rail")
    assert dash.status_code == 200, dash.text
    body = dash.json()
    assert body["utility"] == "rail"
    assert body["asset_count"] == 12
    assert body["assessment_kind"] == "rule_based_condition_assessment"
    assert len(body["zone_summary"]) == 4

    corridor = client.get("/api/dashboard/corridor")
    assert corridor.status_code == 200, corridor.text
    kinds = {u["utility"] for u in corridor.json()["utilities"]}
    assert kinds == _CORRIDOR_KINDS
    assert len(kinds) == 9

    # GIS — 12 Points.
    gis = client.get("/api/gis/layers", params={"utility": "rail"})
    assert gis.status_code == 200, gis.text
    features = gis.json()["assets"]["features"]
    assert gis.json()["assets"]["meta"]["feature_count"] == 12
    assert len(features) == 12
    assert all(f["geometry"]["type"] == "Point" for f in features)
    assert {f["properties"]["asset_id"] for f in features} == set(RAIL_ASSET_IDS)

    # Technicians + seed WOs.
    techs = client.get("/api/technicians", params={"utility": "rail"}).json()
    tech_ids = {t["id"] for t in techs}
    assert set(RAIL_TECHNICIAN_IDS).issubset(tech_ids)
    assert all(
        t["utility_kinds"] == ["rail"]
        for t in techs
        if t["id"] in RAIL_TECHNICIAN_IDS
    )

    wos = client.get("/api/work-orders", params={"utility": "rail"}).json()
    by_wo = {w["id"]: w for w in wos}
    assert "WO-SEED-012" in by_wo
    assert "WO-SEED-013" in by_wo
    assert by_wo["WO-SEED-012"]["status"] == "open"
    assert by_wo["WO-SEED-012"]["assigned_technician_id"] is None
    assert by_wo["WO-SEED-012"]["asset_id"] == "SIG-C-01"
    assert by_wo["WO-SEED-013"]["status"] == "open"
    assert by_wo["WO-SEED-013"]["assigned_technician_id"] is None
    assert by_wo["WO-SEED-013"]["asset_id"] == "SID-A-01"

    # Deps DEP-POC-015…018; FDR critical impact lists TRAC/SIG; health not mutated.
    deps = client.get("/api/dependencies").json()
    by_dep = {d["id"]: d for d in deps}
    assert by_dep["DEP-POC-015"]["source_asset_id"] == "FDR-A-01"
    assert by_dep["DEP-POC-015"]["target_asset_id"] == "TRAC-A-01"
    assert by_dep["DEP-POC-015"]["target_utility"] == "rail"
    assert by_dep["DEP-POC-015"]["dependency_type"] == "supplies"
    assert by_dep["DEP-POC-016"]["source_asset_id"] == "FDR-C-01"
    assert by_dep["DEP-POC-016"]["target_asset_id"] == "TRAC-C-01"
    assert by_dep["DEP-POC-017"]["source_asset_id"] == "FDR-A-01"
    assert by_dep["DEP-POC-017"]["target_asset_id"] == "SIG-A-01"
    assert by_dep["DEP-POC-018"]["source_asset_id"] == "FDR-C-01"
    assert by_dep["DEP-POC-018"]["target_asset_id"] == "SIG-C-01"

    db = SessionLocal()
    try:
        trac_before = float(db.get(Asset, "TRAC-A-01").health)
        sig_before = float(db.get(Asset, "SIG-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        affected = {a["asset_id"] for a in impact["affected_assets"]}
        assert "TRAC-A-01" in affected
        assert "SIG-A-01" in affected
        assert "rail" in impact["affected_utilities"]
        db.refresh(db.get(Asset, "TRAC-A-01"))
        db.refresh(db.get(Asset, "SIG-A-01"))
        assert float(db.get(Asset, "TRAC-A-01").health) == trac_before
        assert float(db.get(Asset, "SIG-A-01").health) == sig_before
    finally:
        db.close()

    # Resilience slice; available + unavailable == 9.
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        assert "rail" in {s.id for s in diag.slices}
        assert diag.utilities_available + diag.utilities_unavailable == 9
        rail = next(s for s in diag.slices if s.id == "rail")
        assert rail.kind == "operational"
        evidence = " ".join(rail.evidence).lower()
        assert (
            "dashboard/rail" in evidence
            or "rule-based" in evidence
            or "not ml" in evidence
            or "telemetry" in evidence
        )
    finally:
        db.close()

    # Twin what-if does not change live asset health/status.
    before_asset = next(
        a
        for a in client.get("/api/assets", params={"utility": "rail"}).json()
        if a["id"] == "SIG-A-01"
    )
    twin = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SIG-A-01",
            "parameter": "signal_ok",
            "absolute_value": 0.0,
        },
    )
    assert twin.status_code == 200, twin.text
    assert twin.json()["projected_condition"] == "unavailable"
    assert twin.json()["physics_based"] is False
    after_asset = next(
        a
        for a in client.get("/api/assets", params={"utility": "rail"}).json()
        if a["id"] == "SIG-A-01"
    )
    assert after_asset["health"] == before_asset["health"]
    assert after_asset["status"] == before_asset["status"]

    traction_twin = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "TRAC-A-01",
            "parameter": "substation_online",
            "absolute_value": 0.0,
        },
    )
    assert traction_twin.status_code == 200, traction_twin.text
    assert traction_twin.json()["projected_condition"] == "unavailable"

    # Alerts under stress — signal_ok offline; no auto-WO.
    db = SessionLocal()
    try:
        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.services.telemetry_service import TelemetryService

        wo_mid = db.query(WorkOrder).count()
        asset = db.get(Asset, "SIG-B-01")
        assert asset is not None
        profile = dict(asset.profile or {})
        profile.update(
            {
                "nominal_power_draw_kw": 12.0,
                "power_draw_kw": 11.8,
                "signal_ok": 0.0,
                "interlocking_ok": 1.0,
            }
        )
        asset.profile = profile
        db.flush()
        svc = TelemetryService(db)
        for _ in range(3):
            svc.persist_envelope(
                asset_id="SIG-B-01",
                metric_key="signal_ok",
                envelope=TelemetryEnvelope(
                    value=0.0,
                    unit="0-1",
                    quality="good",
                    metric_key="signal_ok",
                ),
                utility_kind="rail",
                evaluate_power=False,
                evaluate_gas=False,
                evaluate_communications=False,
                evaluate_road=False,
                evaluate_buildings=False,
                evaluate_renewables=False,
                evaluate_airport=False,
                evaluate_rail=True,
            )
        db.refresh(asset)
        assert asset.profile.get("condition") in {"unavailable", "critical"}
        open_offline = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "SIG-B-01",
                Alert.alert_code == "signal_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        assert open_offline >= 1
        assert db.query(WorkOrder).count() == wo_mid
        assert db.query(WorkOrder).count() >= wo_before  # seed WOs still present
    finally:
        db.close()

    # Forecast cold honesty — GET never trains; Persistence / train_required when no artifact.
    missing = Path("prophet_rail_traction_load_TRAC-A-01_u414_missing.pkl")
    fsvc = RailForecastService(MagicMock())
    with (
        patch(
            "app.services.rail_forecast_service.resolve_traction_substation_asset_ids",
            return_value=["TRAC-A-01"],
        ),
        patch.object(
            fsvc._datasets,
            "readiness_report",
            return_value=[
                RailTractionDataReadiness(
                    asset_id="TRAC-A-01",
                    zone_id="zone-a",
                    first_observed_at=None,
                    last_observed_at=None,
                    raw_reading_count=1000,
                    resampled_observation_count=180,
                    missing_data_pct=2.0,
                    sampling_interval="1min",
                    sufficient_history=True,
                    observed_span_seconds=10800.0,
                    readiness_threshold_seconds=7200.0,
                    explanation="u414 fixture ready",
                )
            ],
        ),
        patch(
            "app.services.rail_forecast_service.prophet_rail_traction_load_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.rail_forecast_service.train_rail_traction_prophet"
        ) as train_mock,
    ):
        status = fsvc.status("TRAC-A-01")
        assert status.train_required is True
        assert status.status == "train_required"
        train_mock.assert_not_called()

    # Live API GET forecast never invokes train (artifact may or may not exist on disk).
    with patch(
        "app.services.rail_forecast_service.train_rail_traction_prophet"
    ) as api_train:
        fr = client.get("/api/predictions/rail/forecast/TRAC-A-01")
        assert fr.status_code == 200, fr.text
        api_train.assert_not_called()
        fbody = fr.json()
        assert fbody["utility_kind"] == "rail"
        assert fbody["target_metric"] == "traction_load_pct"
        assert fbody["model_id"] in {MODEL_ID_PROPHET, MODEL_ID_PERSISTENCE}
        if fbody.get("fallback_used"):
            assert fbody["model_id"] == MODEL_ID_PERSISTENCE

    for non_trac in ("SIG-A-01", "SID-A-01"):
        bad = client.get(f"/api/predictions/rail/forecast/{non_trac}")
        assert bad.status_code == 404

    # PdM — honest status; GET never trains; non-SIG rejected.
    with patch(
        "app.services.rail_predictive_maintenance_service.train_rail_xgboost"
    ) as pdm_train:
        st = client.get("/api/predictions/rail/maintenance/status")
        assert st.status_code == 200, st.text
        pdm_train.assert_not_called()
        sbody = st.json()
        assert sbody["artifact_path"] == "xgboost_rail_signalling_pdm.pkl"
        assert sbody["inference"] in {"available", "train_required"}
        assert "expected_model_version" in sbody

    db = SessionLocal()
    try:
        psvc = RailPredictiveMaintenanceService(db)
        for aid in ("TRAC-A-01", "SID-A-01"):
            with pytest.raises(ValidationAppError, match="signalling_cabin"):
                psvc.predict_asset(aid)
    finally:
        db.close()

    maint_list = client.get("/api/predictions/rail/maintenance")
    # 200 with SIG rows, or 4xx when not trained — either is honest.
    if maint_list.status_code == 200:
        rows = maint_list.json()
        if isinstance(rows, list):
            ids = {r.get("asset_id") for r in rows}
        else:
            ids = {
                r.get("asset_id")
                for r in rows.get("predictions", rows.get("items", []))
            }
        assert ids.isdisjoint({"TRAC-A-01", "SID-A-01", "TRAC-B-01", "SID-B-01"})
        assert all((i or "").startswith("SIG-") for i in ids if i) or ids == set()
    else:
        assert maint_list.status_code in {400, 404, 422}


def test_u414_oi_rule_path_and_xgboost_gated() -> None:
    """Rule rail_* reachable; xgboost code only when predictions exist."""
    seed_all()
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)

    assert _infer_recommendation_source("rail_signal_offline") == "telemetry"
    assert _infer_recommendation_source("rail_power_draw_critical") == "telemetry"
    assert (
        _infer_recommendation_source("rail_xgboost_maintenance_risk") == "maintenance"
    )

    drafts = OperationalIntelligenceService.rail_maintenance_prediction_rules(
        intel,
        [
            {
                "asset_id": "SIG-D-01",
                "asset_name": "Zone D Signalling Cabin",
                "affected_zone": "zone-d",
                "maintenance_risk": 0.82,
                "risk_level": "high",
                "model_version": "rail_signalling_pdm_xgboost_v1",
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
    assert not any((c or "").startswith("rail_xgboost_") for c in codes)

    import app.services.recommendation_service as rec_mod

    src = inspect.getsource(rec_mod.RecommendationService._drafts)
    assert "WorkOrder" not in src
    assert "work_order" not in src.lower()


def test_u414_health_module_no_weather_env_imports() -> None:
    """Static lock: rail health.py must not import weather/env stacks."""
    source = _HEALTH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_substr = (
        "weather",
        "open_meteo",
        "environment",
        "aqi",
        "WeatherService",
        "OpenMeteo",
        "alert_producer",
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                names = [node.module or ""] + [a.name for a in node.names]
            joined = " ".join(names).lower()
            for bad in forbidden_substr:
                assert bad.lower() not in joined, f"forbidden import touch: {names}"


def test_u414_optional_forecast_train_leg_when_prophet_present(tmp_path: Path) -> None:
    """Optional: real Prophet train when prophet installed (not required for closure)."""
    pytest.importorskip("prophet")
    from datetime import datetime, timedelta, timezone

    import pandas as pd

    from app.ml.rail.constants import MODEL_VERSION_RAIL_PROPHET, TARGET_METRIC_KEY
    from app.ml.rail.dataset import RailTractionDataReadiness
    from app.ml.rail.prophet_model import (
        predict_rail_traction_prophet,
        train_rail_traction_prophet,
    )

    asset_id = "TRAC-A-01"
    index = pd.date_range(
        start=datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc),
        periods=40,
        freq="1min",
        tz="UTC",
    )
    series = pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [62.0 + (i % 4) for i in range(40)],
            "asset_id": asset_id,
        }
    )
    readiness = RailTractionDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        first_observed_at=index[0].to_pydatetime(),
        last_observed_at=index[-1].to_pydatetime(),
        raw_reading_count=1000,
        resampled_observation_count=180,
        missing_data_pct=1.0,
        sampling_interval="1min",
        sufficient_history=True,
        observed_span_seconds=10800.0,
        readiness_threshold_seconds=7200.0,
        explanation="u414 optional train",
    )
    path = tmp_path / f"prophet_rail_traction_load_{asset_id}.pkl"
    artifact = train_rail_traction_prophet(
        series,
        asset_id=asset_id,
        readiness=readiness,
        require_readiness=True,
        artifact_path=path,
    )
    assert path.exists()
    assert artifact.model_version == MODEL_VERSION_RAIL_PROPHET
    fc = predict_rail_traction_prophet(
        artifact, horizon=timedelta(minutes=3), interval="1min"
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
