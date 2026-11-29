"""Stage 1 — Road live dashboard aggregation for Command Center / Utilities."""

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
    road_condition_to_posture,
)
from app.simulator.road.asset_simulator import RoadAssetSimulator
from app.simulator.road.scenarios import RoadScenarioMode


def test_road_condition_to_posture_mapping() -> None:
    assert road_condition_to_posture("healthy", api_status="healthy") == "HEALTHY"
    assert road_condition_to_posture("warning", api_status="healthy") == "STABLE"
    assert road_condition_to_posture("high_risk", api_status="healthy") == "DEGRADED"
    assert road_condition_to_posture("critical", api_status="healthy") == "CRITICAL"
    assert road_condition_to_posture("unavailable", api_status="healthy") == "UNAVAILABLE"
    assert road_condition_to_posture("healthy", api_status="error") == "UNAVAILABLE"


def test_road_dashboard_missing_telemetry_is_insufficient() -> None:
    """Road assets present but no latest telemetry → unavailable + null averages."""
    from unittest.mock import patch

    seed_all()
    db = SessionLocal()
    try:
        svc = DashboardService(db)
        with patch.object(svc._telemetry, "latest_rows", return_value=[]):
            dash = svc.road_dashboard()
        assert dash.utility == "road"
        assert dash.assessment_kind == "rule_based_condition_assessment"
        assert dash.asset_count == 8
        assert dash.live_telemetry_points == 0
        assert dash.api_status == "insufficient_data"
        assert dash.overall_condition == "unavailable"
        assert dash.average_avg_speed_kmh is None
        assert dash.average_traffic_volume_vph is None
        assert dash.average_congestion_index is None
        assert dash.average_surface_condition_index is None
        assert dash.average_lane_availability is None
        assert all(z.average_congestion_index is None for z in dash.zone_summary)
    finally:
        db.close()


def test_road_dashboard_with_simulator_telemetry() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=11, mode=RoadScenarioMode.MIXED)
        for _ in range(6):
            sim.persist_tick()
        dash = DashboardService(db).road_dashboard()
        assert dash.utility == "road"
        assert dash.asset_count == 8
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
        # At least one operational metric should be present after ticks.
        assert (
            dash.average_congestion_index is not None
            or dash.average_lane_availability is not None
            or dash.average_avg_speed_kmh is not None
        )
    finally:
        db.close()


def test_road_dashboard_api_route() -> None:
    client = TestClient(app)
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/dashboard/road" in paths
    resp = client.get("/api/dashboard/road")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["utility"] == "road"
    assert "zone_summary" in body
    assert "average_congestion_index" in body
    assert body["assessment_kind"] == "rule_based_condition_assessment"


def test_corridor_dashboard_includes_road() -> None:
    client = TestClient(app)
    res = client.get("/api/dashboard/corridor")
    assert res.status_code == 200, res.text
    body = res.json()
    kinds = {u["utility"] for u in body["utilities"]}
    assert "road" in kinds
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
    road = next(u for u in body["utilities"] if u["utility"] == "road")
    assert "posture" in road
    assert "asset_count" in road


def test_road_unavailable_does_not_force_corridor_posture() -> None:
    """Road with no telemetry (UNAVAILABLE) must not drag overall corridor posture."""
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
    # No telemetry / insufficient_data → unavailable condition → UNAVAILABLE posture.
    road = RoadDashboardOut(
        overall_health=0.0,
        overall_condition="unavailable",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[],
        asset_count=8,
        utility="road",
        api_status="insufficient_data",
        live_telemetry_points=0,
        average_avg_speed_kmh=None,
        average_traffic_volume_vph=None,
        average_congestion_index=None,
        average_surface_condition_index=None,
        average_lane_availability=None,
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

    road_snap = next(u for u in body["utilities"] if u["utility"] == "road")
    assert road_snap["available"] is False
    assert road_snap["posture"] == "UNAVAILABLE"
    assert road_snap["api_status"] == "insufficient_data"
    assert road_snap["overall_condition"] == "unavailable"
    # Overall derives from healthy peers — Road unavailability must not force
    # UNAVAILABLE / DEGRADED / CRITICAL.
    assert body["overall_posture"] == "HEALTHY"
    assert body["overall_posture"] not in {"UNAVAILABLE", "DEGRADED", "CRITICAL"}
