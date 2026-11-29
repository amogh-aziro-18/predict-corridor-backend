"""Phase U2.14 — Renewables corridor closure smoke (ops U2.1–12 + ML U2.13).

End-to-end ladder check after ``seed_all()``. No new product features.
Prophet / XGBoost optional legs use ``importorskip`` only where a real train
path is exercised; cold-path honesty runs without those deps.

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
from app.db.seed.technicians_catalog import RENEWABLES_TECHNICIAN_IDS
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset, Sensor, Utility, WorkOrder
from app.main import app
from app.ml.renewables.constants import MODEL_ID_PERSISTENCE, MODEL_ID_PROPHET
from app.ml.renewables.dataset import RenewablesGenerationDataReadiness
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.renewables_forecast_service import RenewablesForecastService
from app.services.renewables_predictive_maintenance_service import (
    RenewablesPredictiveMaintenanceService,
)
from app.services.resilience_diagnostic_service import ResilienceDiagnosticService
from app.simulator.renewables.asset_simulator import RenewablesAssetSimulator
from app.simulator.renewables.scenarios import RenewablesScenarioMode
from app.utilities.renewables.seed_catalog import (
    RENEWABLES_ASSET_IDS,
    RENEWABLES_UTILITY,
)

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1]
    / "app"
    / "utilities"
    / "renewables"
    / "health.py"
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

_EXPECTED_SENSORS = 36  # 12 assets × 3 metrics
_EXPECTED_TICK_POINTS = 36


def _client() -> TestClient:
    return TestClient(app)


def _mixed_ticks(*, ticks: int = 4, seed: int = 14) -> None:
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db,
            seed=seed,
            mode=RenewablesScenarioMode.MIXED,
            weather_enabled=False,
        )
        for _ in range(ticks):
            assert sim.persist_tick() == _EXPECTED_TICK_POINTS
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Primary corridor ops + ML honesty flow
# ---------------------------------------------------------------------------


def test_u214_renewables_corridor_ops_and_ml_smoke() -> None:
    """Seed → mixed sim → dashboard/GIS/deps/resilience/twin/techs + ML cold honesty."""
    counts = seed_all()
    assert counts["utilities"] == 9
    assert RENEWABLES_UTILITY["id"] == "util-renewables-01"

    db = SessionLocal()
    try:
        util = db.get(Utility, "util-renewables-01")
        assert util is not None
        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()
        assert len(assets) == 12
        assert {a.id for a in assets} == set(RENEWABLES_ASSET_IDS)
        assert {a.zone_id for a in assets} == {
            "zone-a",
            "zone-b",
            "zone-c",
            "zone-d",
        }
        assert {a.type for a in assets} == {
            "solar_array",
            "wind_turbine",
            "inverter_station",
        }
        sensor_total = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "renewables")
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
        sample = db.get(Asset, "INV-D-01")
        assert sample is not None
        assert sample.utility_kind == "renewables"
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

    # Dashboard + corridor (8 utilities including renewables + airport).
    dash = client.get("/api/dashboard/renewables")
    assert dash.status_code == 200, dash.text
    body = dash.json()
    assert body["utility"] == "renewables"
    assert body["asset_count"] == 12
    assert body["assessment_kind"] == "rule_based_condition_assessment"
    assert len(body["zone_summary"]) == 4

    corridor = client.get("/api/dashboard/corridor")
    assert corridor.status_code == 200, corridor.text
    kinds = {u["utility"] for u in corridor.json()["utilities"]}
    assert kinds == _CORRIDOR_KINDS
    assert len(kinds) == 9

    # GIS — 12 Points.
    gis = client.get("/api/gis/layers", params={"utility": "renewables"})
    assert gis.status_code == 200, gis.text
    features = gis.json()["assets"]["features"]
    assert gis.json()["assets"]["meta"]["feature_count"] == 12
    assert len(features) == 12
    assert all(f["geometry"]["type"] == "Point" for f in features)
    assert {f["properties"]["asset_id"] for f in features} == set(RENEWABLES_ASSET_IDS)

    # Technicians + seed WOs.
    techs = client.get("/api/technicians", params={"utility": "renewables"}).json()
    tech_ids = {t["id"] for t in techs}
    assert set(RENEWABLES_TECHNICIAN_IDS).issubset(tech_ids)
    assert all(t["utility_kinds"] == ["renewables"] for t in techs if t["id"] in RENEWABLES_TECHNICIAN_IDS)

    wos = client.get("/api/work-orders", params={"utility": "renewables"}).json()
    by_wo = {w["id"]: w for w in wos}
    assert "WO-SEED-008" in by_wo
    assert "WO-SEED-009" in by_wo
    assert by_wo["WO-SEED-008"]["status"] == "open"
    assert by_wo["WO-SEED-008"]["assigned_technician_id"] is None
    assert by_wo["WO-SEED-009"]["status"] == "open"
    assert by_wo["WO-SEED-009"]["assigned_technician_id"] is None

    # Deps DEP-POC-009/010; FDR critical impact lists INV; health not mutated.
    deps = client.get("/api/dependencies").json()
    by_dep = {d["id"]: d for d in deps}
    assert by_dep["DEP-POC-009"]["source_asset_id"] == "FDR-A-01"
    assert by_dep["DEP-POC-009"]["target_asset_id"] == "INV-A-01"
    assert by_dep["DEP-POC-009"]["target_utility"] == "renewables"
    assert by_dep["DEP-POC-010"]["source_asset_id"] == "FDR-C-01"
    assert by_dep["DEP-POC-010"]["target_asset_id"] == "INV-C-01"

    db = SessionLocal()
    try:
        inv_before = float(db.get(Asset, "INV-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert "INV-A-01" in {a["asset_id"] for a in impact["affected_assets"]}
        assert "renewables" in impact["affected_utilities"]
        db.refresh(db.get(Asset, "INV-A-01"))
        assert float(db.get(Asset, "INV-A-01").health) == inv_before
    finally:
        db.close()

    # Resilience slice; available + unavailable == 9.
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        assert "renewables" in {s.id for s in diag.slices}
        assert diag.utilities_available + diag.utilities_unavailable == 9
        renewables = next(s for s in diag.slices if s.id == "renewables")
        assert renewables.kind == "operational"
        evidence = " ".join(renewables.evidence).lower()
        assert (
            "dashboard/renewables" in evidence
            or "rule-based" in evidence
            or "not ml" in evidence
        )
    finally:
        db.close()

    # Twin what-if does not change live asset health/status (or baseline telemetry).
    before_asset = next(
        a
        for a in client.get("/api/assets", params={"utility": "renewables"}).json()
        if a["id"] == "INV-C-01"
    )
    twin = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "INV-C-01",
            "parameter": "inverter_online",
            "absolute_value": 0.0,
        },
    )
    assert twin.status_code == 200, twin.text
    assert twin.json()["projected_condition"] == "unavailable"
    assert twin.json()["physics_based"] is False
    after_asset = next(
        a
        for a in client.get("/api/assets", params={"utility": "renewables"}).json()
        if a["id"] == "INV-C-01"
    )
    assert after_asset["health"] == before_asset["health"]
    assert after_asset["status"] == before_asset["status"]

    sol_twin = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SOL-A-01",
            "parameter": "active_power_kw",
            "absolute_value": 50.0,
        },
    )
    assert sol_twin.status_code == 200, sol_twin.text

    # Alerts under stress — set-diff codes possible; no auto-WO.
    db = SessionLocal()
    try:
        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.services.telemetry_service import TelemetryService

        wo_mid = db.query(WorkOrder).count()
        asset = db.get(Asset, "INV-A-01")
        assert asset is not None
        profile = dict(asset.profile or {})
        profile.update(
            {
                "nominal_active_power_kw": 750.0,
                "nominal_inverter_efficiency_pct": 96.0,
                "active_power_kw": 0.0,
                "inverter_efficiency_pct": 96.0,
                "inverter_online": 0.0,
            }
        )
        asset.profile = profile
        db.flush()
        svc = TelemetryService(db)
        for _ in range(3):
            svc.persist_envelope(
                asset_id="INV-A-01",
                metric_key="inverter_online",
                envelope=TelemetryEnvelope(
                    value=0.0,
                    unit="0-1",
                    quality="good",
                    metric_key="inverter_online",
                ),
                utility_kind="renewables",
                evaluate_power=False,
                evaluate_gas=False,
                evaluate_communications=False,
                evaluate_road=False,
                evaluate_buildings=False,
                evaluate_renewables=True,
            )
        db.refresh(asset)
        assert asset.profile.get("condition") in {"unavailable", "critical"}
        open_offline = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "INV-A-01",
                Alert.alert_code == "inverter_offline",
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
    missing = Path("prophet_renewables_active_power_SOL-A-01_u214_missing.pkl")
    fsvc = RenewablesForecastService(MagicMock())
    with (
        patch(
            "app.services.renewables_forecast_service.resolve_generation_asset_ids",
            return_value=["SOL-A-01"],
        ),
        patch.object(
            fsvc._datasets,
            "readiness_report",
            return_value=[
                RenewablesGenerationDataReadiness(
                    asset_id="SOL-A-01",
                    zone_id="zone-a",
                    asset_type="solar_array",
                    first_observed_at=None,
                    last_observed_at=None,
                    raw_reading_count=1000,
                    resampled_observation_count=180,
                    missing_data_pct=2.0,
                    sampling_interval="1min",
                    sufficient_history=True,
                    observed_span_seconds=10800.0,
                    readiness_threshold_seconds=7200.0,
                    explanation="u214 fixture ready",
                )
            ],
        ),
        patch(
            "app.services.renewables_forecast_service.prophet_renewables_active_power_path",
            return_value=missing,
        ),
        patch.object(Path, "exists", return_value=False),
        patch(
            "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
        ) as train_mock,
    ):
        status = fsvc.status("SOL-A-01")
        assert status.train_required is True
        assert status.status == "train_required"

    # Live API GET forecast never invokes train (artifact may or may not exist on disk).
    with patch(
        "app.services.renewables_forecast_service.train_renewables_active_power_prophet"
    ) as api_train:
        fr = client.get("/api/predictions/renewables/forecast/SOL-A-01")
        assert fr.status_code == 200, fr.text
        api_train.assert_not_called()
        fbody = fr.json()
        assert fbody["utility_kind"] == "renewables"
        assert fbody["target_metric"] == "active_power_kw"
        assert fbody["model_id"] in {MODEL_ID_PROPHET, MODEL_ID_PERSISTENCE}
        if fbody.get("fallback_used"):
            assert fbody["model_id"] == MODEL_ID_PERSISTENCE

    inv_fc = client.get("/api/predictions/renewables/forecast/INV-A-01")
    assert inv_fc.status_code == 404

    # PdM — honest status; GET never trains; SOL/WT rejected.
    with patch(
        "app.services.renewables_predictive_maintenance_service.train_renewables_xgboost"
    ) as pdm_train:
        st = client.get("/api/predictions/renewables/maintenance/status")
        assert st.status_code == 200, st.text
        pdm_train.assert_not_called()
        sbody = st.json()
        assert sbody["artifact_path"] == "xgboost_renewables_inverter_pdm.pkl"
        assert sbody["inference"] in {"available", "train_required"}
        assert "expected_model_version" in sbody

    db = SessionLocal()
    try:
        psvc = RenewablesPredictiveMaintenanceService(db)
        with pytest.raises(ValidationAppError, match="inverter_station"):
            psvc.predict_asset("SOL-A-01")
        with pytest.raises(ValidationAppError, match="inverter_station"):
            psvc.predict_asset("WT-A-01")
    finally:
        db.close()

    maint_list = client.get("/api/predictions/renewables/maintenance")
    # 200 with INV rows, or 4xx when not trained — either is honest.
    if maint_list.status_code == 200:
        rows = maint_list.json()
        if isinstance(rows, list):
            ids = {r.get("asset_id") for r in rows}
        else:
            ids = {r.get("asset_id") for r in rows.get("predictions", rows.get("items", []))}
        assert ids.isdisjoint({"SOL-A-01", "WT-A-01", "SOL-B-01", "WT-B-01"})
        assert all(
            (i or "").startswith("INV-") for i in ids if i
        ) or ids == set()
    else:
        assert maint_list.status_code in {400, 404, 422}


def test_u214_oi_rule_path_and_xgboost_gated() -> None:
    """Rule renewables_* reachable; xgboost code only when predictions exist."""
    seed_all()
    intel = OperationalIntelligenceService.__new__(OperationalIntelligenceService)

    # Telemetry-style rule draft path still available via OI helper + source inference.
    assert _infer_recommendation_source("renewables_inverter_offline") == "telemetry"
    assert (
        _infer_recommendation_source("renewables_xgboost_maintenance_risk")
        == "maintenance"
    )

    drafts = OperationalIntelligenceService.renewables_maintenance_prediction_rules(
        intel,
        [
            {
                "asset_id": "INV-D-01",
                "asset_name": "Zone D Inverter",
                "affected_zone": "zone-d",
                "maintenance_risk": 0.82,
                "risk_level": "high",
                "model_version": "renewables_inverter_pdm_xgboost_v1",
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

    import app.services.recommendation_service as rec_mod

    src = inspect.getsource(rec_mod.RecommendationService._drafts)
    assert "WorkOrder" not in src
    assert "work_order" not in src.lower()


def test_u214_health_module_no_weather_env_imports() -> None:
    """Static lock: renewables health.py must not import weather/env stacks."""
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


def test_u214_optional_forecast_train_leg_when_prophet_present(tmp_path: Path) -> None:
    """Optional: real Prophet train when prophet installed (not required for closure)."""
    pytest.importorskip("prophet")
    from datetime import datetime, timedelta, timezone

    import pandas as pd

    from app.ml.renewables.constants import MODEL_VERSION_RENEWABLES_PROPHET, TARGET_METRIC_KEY
    from app.ml.renewables.dataset import RenewablesGenerationDataReadiness
    from app.ml.renewables.prophet_model import (
        predict_renewables_active_power_prophet,
        train_renewables_active_power_prophet,
    )

    asset_id = "WT-A-01"
    index = pd.date_range(
        start=datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc),
        periods=40,
        freq="1min",
        tz="UTC",
    )
    series = pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: [400.0 + (i % 4) for i in range(40)],
            "asset_id": asset_id,
        }
    )
    readiness = RenewablesGenerationDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        asset_type="wind_turbine",
        first_observed_at=index[0].to_pydatetime(),
        last_observed_at=index[-1].to_pydatetime(),
        raw_reading_count=1000,
        resampled_observation_count=180,
        missing_data_pct=1.0,
        sampling_interval="1min",
        sufficient_history=True,
        observed_span_seconds=10800.0,
        readiness_threshold_seconds=7200.0,
        explanation="u214 optional train",
    )
    path = tmp_path / f"prophet_renewables_active_power_{asset_id}.pkl"
    artifact = train_renewables_active_power_prophet(
        series,
        asset_id=asset_id,
        readiness=readiness,
        require_readiness=True,
        artifact_path=path,
    )
    assert path.exists()
    assert artifact.model_version == MODEL_VERSION_RENEWABLES_PROPHET
    fc = predict_renewables_active_power_prophet(
        artifact, horizon=timedelta(minutes=3), interval="1min"
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
