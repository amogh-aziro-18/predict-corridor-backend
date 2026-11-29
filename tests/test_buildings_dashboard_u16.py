"""U1.6 — Buildings live dashboard aggregation + corridor composition."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.schemas.dashboard import (
    AirportDashboardOut,
    BuildingsDashboardOut,
    CommunicationsDashboardOut,
    GasDashboardOut,
    PowerDashboardOut,
    RailDashboardOut,
    RenewablesDashboardOut,
    RoadDashboardOut,
    WaterDashboardOut,
)
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.dashboard_service import (
    DashboardService,
    buildings_condition_to_posture,
)
from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
from app.simulator.buildings.scenarios import BuildingsScenarioMode


def test_buildings_condition_to_posture_mapping() -> None:
    assert buildings_condition_to_posture("healthy", api_status="healthy") == "HEALTHY"
    assert buildings_condition_to_posture("warning", api_status="healthy") == "STABLE"
    assert buildings_condition_to_posture("high_risk", api_status="healthy") == "DEGRADED"
    assert buildings_condition_to_posture("critical", api_status="healthy") == "CRITICAL"
    assert (
        buildings_condition_to_posture("unavailable", api_status="healthy") == "UNAVAILABLE"
    )
    assert buildings_condition_to_posture("healthy", api_status="error") == "UNAVAILABLE"


def test_buildings_dashboard_missing_telemetry_is_insufficient() -> None:
    seed_all()
    db = SessionLocal()
    try:
        svc = DashboardService(db)
        with patch.object(svc._telemetry, "latest_rows", return_value=[]):
            dash = svc.buildings_dashboard()
        assert dash.utility == "buildings"
        assert dash.assessment_kind == "rule_based_condition_assessment"
        assert dash.asset_count == 16
        assert dash.live_telemetry_points == 0
        assert dash.api_status == "insufficient_data"
        assert dash.overall_condition == "unavailable"
        assert dash.average_space_temp_c is None
        assert dash.average_hvac_load_pct is None
        assert dash.average_power_draw_kw is None
        assert all(z.average_space_temp_c is None for z in dash.zone_summary)
    finally:
        db.close()


def test_buildings_dashboard_with_simulator_telemetry() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=11, mode=BuildingsScenarioMode.MIXED)
        for _ in range(4):
            sim.persist_tick()
        dash = DashboardService(db).buildings_dashboard()
        assert dash.utility == "buildings"
        assert dash.asset_count == 16
        assert dash.live_telemetry_points > 0
        assert dash.api_status == "healthy"
        assert dash.overall_condition in {
            "healthy",
            "warning",
            "high_risk",
            "critical",
            "unavailable",
        }
        zone_ids = [z.zone_id for z in dash.zone_summary]
        assert zone_ids[:4] == ["zone-a", "zone-b", "zone-c", "zone-d"]
        assert all(z.asset_count == 4 for z in dash.zone_summary[:4])
        assert (
            dash.average_space_temp_c is not None
            or dash.average_hvac_load_pct is not None
            or dash.average_power_draw_kw is not None
        )
    finally:
        db.close()


def test_buildings_dashboard_api_route() -> None:
    client = TestClient(app)
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/dashboard/buildings" in paths
    resp = client.get("/api/dashboard/buildings")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["utility"] == "buildings"
    assert "zone_summary" in body
    assert "average_space_temp_c" in body
    assert body["assessment_kind"] == "rule_based_condition_assessment"


def test_corridor_dashboard_includes_buildings() -> None:
    client = TestClient(app)
    res = client.get("/api/dashboard/corridor")
    assert res.status_code == 200, res.text
    body = res.json()
    kinds = {u["utility"] for u in body["utilities"]}
    assert "buildings" in kinds
    assert kinds == {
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
    buildings = next(u for u in body["utilities"] if u["utility"] == "buildings")
    assert "posture" in buildings
    assert "asset_count" in buildings


def test_buildings_unavailable_does_not_force_corridor_posture() -> None:
    seed_all()
    client = TestClient(app)

    water = WaterDashboardOut(
        overall_health=96.0,
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=12,
        average_pressure=3.1,
        average_flow=120.0,
        utility="water",
        api_status="healthy",
    )
    power = PowerDashboardOut(
        overall_health=94.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=12,
        utility="power",
        api_status="healthy",
    )
    gas = GasDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=12,
        utility="gas",
        api_status="healthy",
    )
    communications = CommunicationsDashboardOut(
        overall_health=98.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=8,
        utility="communications",
        api_status="healthy",
    )
    road = RoadDashboardOut(
        overall_health=97.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=8,
        utility="road",
        api_status="healthy",
    )
    buildings = BuildingsDashboardOut(
        overall_health=0.0,
        overall_condition="unavailable",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=16,
        utility="buildings",
        api_status="insufficient_data",
        live_telemetry_points=0,
        average_space_temp_c=None,
        average_hvac_load_pct=None,
        average_power_draw_kw=None,
    )
    renewables = RenewablesDashboardOut(
        overall_health=96.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=12,
        utility="renewables",
        api_status="healthy",
    )
    airport = AirportDashboardOut(
        overall_health=96.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=16,
        utility="airport",
        api_status="healthy",
    )
    rail = RailDashboardOut(
        overall_health=96.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=12,
        utility="rail",
        api_status="healthy",
    )

    with (
        patch(
            "app.services.dashboard_service.DashboardService.water_dashboard",
            return_value=water,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.power_dashboard",
            return_value=power,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.gas_dashboard",
            return_value=gas,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.communications_dashboard",
            return_value=communications,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.road_dashboard",
            return_value=road,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.buildings_dashboard",
            return_value=buildings,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.renewables_dashboard",
            return_value=renewables,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.airport_dashboard",
            return_value=airport,
        ),
        patch(
            "app.services.dashboard_service.DashboardService.rail_dashboard",
            return_value=rail,
        ),
    ):
        body = client.get("/api/dashboard/corridor").json()

    snap = next(u for u in body["utilities"] if u["utility"] == "buildings")
    assert snap["available"] is False
    assert snap["posture"] == "UNAVAILABLE"
    assert body["overall_posture"] == "HEALTHY"
