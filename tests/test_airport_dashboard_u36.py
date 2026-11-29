"""U3.6 — Airport live dashboard aggregation + corridor composition (9th utility)."""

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
    airport_condition_to_posture,
)
from app.simulator.airport.asset_simulator import AirportAssetSimulator
from app.simulator.airport.scenarios import AirportScenarioMode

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


def test_airport_condition_to_posture_mapping() -> None:
    assert airport_condition_to_posture("healthy", api_status="healthy") == "HEALTHY"
    assert airport_condition_to_posture("warning", api_status="healthy") == "STABLE"
    assert airport_condition_to_posture("high_risk", api_status="healthy") == "DEGRADED"
    assert airport_condition_to_posture("critical", api_status="healthy") == "CRITICAL"
    assert (
        airport_condition_to_posture("unavailable", api_status="healthy")
        == "UNAVAILABLE"
    )
    assert airport_condition_to_posture("healthy", api_status="error") == "UNAVAILABLE"


def test_airport_dashboard_missing_telemetry_is_insufficient() -> None:
    seed_all()
    db = SessionLocal()
    try:
        svc = DashboardService(db)
        with patch.object(svc._telemetry, "latest_rows", return_value=[]):
            dash = svc.airport_dashboard()
        assert dash.utility == "airport"
        assert dash.assessment_kind == "rule_based_condition_assessment"
        assert dash.asset_count == 16
        assert dash.live_telemetry_points == 0
        assert dash.api_status == "insufficient_data"
        assert dash.overall_condition == "unavailable"
        assert dash.average_power_draw_kw is None
        assert dash.average_hvac_load_pct is None
        assert dash.average_fuel_level_pct is None
        assert dash.average_drainage_level_pct is None
        assert dash.lighting_online_count is None
        assert dash.fuel_system_online_count is None
        assert dash.pump_online_count is None
        assert all(z.average_power_draw_kw is None for z in dash.zone_summary)
    finally:
        db.close()


def test_airport_dashboard_with_simulator_telemetry() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=11, mode=AirportScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(4):
            sim.persist_tick()
        dash = DashboardService(db).airport_dashboard()
        assert dash.utility == "airport"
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
            dash.average_power_draw_kw is not None
            or dash.average_hvac_load_pct is not None
            or dash.average_fuel_level_pct is not None
            or dash.average_drainage_level_pct is not None
        )
        assert dash.lighting_total == 4
        assert dash.fuel_system_total == 4
        assert dash.pump_total == 4
    finally:
        db.close()


def test_airport_dashboard_api_route() -> None:
    client = TestClient(app)
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/dashboard/airport" in paths
    resp = client.get("/api/dashboard/airport")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["utility"] == "airport"
    assert "zone_summary" in body
    assert "average_power_draw_kw" in body
    assert body["assessment_kind"] == "rule_based_condition_assessment"


def test_corridor_dashboard_includes_airport() -> None:
    client = TestClient(app)
    res = client.get("/api/dashboard/corridor")
    assert res.status_code == 200, res.text
    body = res.json()
    kinds = {u["utility"] for u in body["utilities"]}
    assert "airport" in kinds
    assert kinds == _CORRIDOR_KINDS
    assert len(kinds) == 9  # Water…Airport (8) + Rail
    airport = next(u for u in body["utilities"] if u["utility"] == "airport")
    assert "posture" in airport
    assert "asset_count" in airport
    assert "Airport" in body["explanation"] or "airport" in body["explanation"].lower()


def test_airport_unavailable_does_not_force_corridor_posture() -> None:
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
        overall_health=96.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=16,
        utility="buildings",
        api_status="healthy",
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
        overall_health=0.0,
        overall_condition="unavailable",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=16,
        utility="airport",
        api_status="insufficient_data",
        live_telemetry_points=0,
        average_power_draw_kw=None,
        average_hvac_load_pct=None,
        average_fuel_level_pct=None,
        average_drainage_level_pct=None,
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

    snap = next(u for u in body["utilities"] if u["utility"] == "airport")
    assert snap["available"] is False
    assert snap["posture"] == "UNAVAILABLE"
    assert body["overall_posture"] == "HEALTHY"
