"""Stage 8.4 — Zone-level resilience intelligence on the corridor diagnostic."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

from app.api.schemas.dashboard import (
    AirportDashboardOut,
    BuildingsDashboardOut,
    CommunicationsDashboardOut,
    CorridorDashboardOut,
    CorridorDependencyExposureOut,
    CorridorUtilityPostureOut,
    GasDashboardOut,
    PowerDashboardOut,
    RailDashboardOut,
    RenewablesDashboardOut,
    RoadDashboardOut,
    WaterDashboardOut,
    ZoneAirportSummaryOut,
    ZoneBuildingsSummaryOut,
    ZoneCommunicationsSummaryOut,
    ZoneGasSummaryOut,
    ZonePowerSummaryOut,
    ZoneRailSummaryOut,
    ZoneRenewablesSummaryOut,
    ZoneRoadSummaryOut,
    ZoneWaterSummaryOut,
)
from app.api.schemas.resilience import (
    ResilienceAssessmentOut,
    ResilienceContextOut,
    ResilienceDriverOut,
    ResilienceInputsAvailabilityOut,
    ResilienceScope,
)
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.services.dashboard_service import compose_corridor_posture
from app.services.resilience_diagnostic_service import ResilienceDiagnosticService


def _util(name: str, posture: str) -> CorridorUtilityPostureOut:
    avail = posture != "UNAVAILABLE"
    return CorridorUtilityPostureOut(
        utility=name,
        available=avail,
        posture=posture,
        overall_health=90.0 if avail else None,
        overall_condition="healthy" if posture == "HEALTHY" else posture.lower(),
        asset_count=2,
        critical_assets=0,
        active_alerts=0,
        api_status="healthy" if avail else "insufficient_data",
    )


def _corridor() -> CorridorDashboardOut:
    utilities = [
        _util("water", "HEALTHY"),
        _util("power", "HEALTHY"),
        _util("gas", "HEALTHY"),
        _util("communications", "HEALTHY"),
        _util("road", "HEALTHY"),
        _util("buildings", "HEALTHY"),
        _util("renewables", "HEALTHY"),
        _util("airport", "HEALTHY"),
        _util("rail", "HEALTHY"),
    ]
    return CorridorDashboardOut(
        overall_posture=compose_corridor_posture([u.posture for u in utilities]),
        utilities=utilities,
        drivers=[],
        explanation="test corridor",
        dependency_exposure=CorridorDependencyExposureOut(available=False),
        evaluated_at=datetime.now(timezone.utc),
        total_assets=10,
        total_critical_assets=0,
        total_active_alerts=0,
    )


def _zone_assessment(
    zone_id: str,
    *,
    dependency: bool = False,
    weather_severity: str | None = "none",
) -> ResilienceAssessmentOut:
    drivers: list[ResilienceDriverOut] = []
    if weather_severity is not None:
        drivers.append(
            ResilienceDriverOut(
                source="weather",
                severity=weather_severity,
                explanation=f"Zone-anchor weather {weather_severity}",
                evidence={"provider": "open-meteo"},
            )
        )
        drivers.append(
            ResilienceDriverOut(
                source="environment",
                severity="none",
                explanation="Zone-anchor environment none",
                evidence={},
            )
        )
    if dependency:
        drivers.append(
            ResilienceDriverOut(
                source="dependency_exposure",
                severity="none",
                explanation="Hypothetical Power→Road exposure",
                evidence={
                    "exposure_count": 1,
                    "affected_utilities": ["road"],
                    "affected_zones": [zone_id],
                    "exposures": [
                        {
                            "source_asset_id": "FDR-A-01",
                            "source_utility": "power",
                            "source_zone": zone_id,
                            "condition": "critical",
                            "affected_assets": [
                                {
                                    "asset_id": "RD-A-01",
                                    "utility": "road",
                                    "zone": zone_id,
                                }
                            ],
                            "hypothetical": True,
                        }
                    ],
                    "hypothetical": True,
                    "contributes_to_overall_posture": False,
                },
            )
        )
    return ResilienceAssessmentOut(
        scope=ResilienceScope.ZONE,
        zone_id=zone_id,
        utility_kind="multi",
        overall_posture="none",
        overall_severity="none",
        drivers=drivers,
        evidence=[],
        assessed_at=datetime.now(timezone.utc),
        forecast_hours=24,
        inputs_available=ResilienceInputsAvailabilityOut(
            weather_available=weather_severity is not None,
            environment_available=weather_severity is not None,
            scenario_available=True,
            assets_available=True,
            dependencies_available=True,
        ),
        inputs_stale=False,
        note="test zone",
    )


def _ctx(*, dependency_zone: str | None = "zone-a") -> ResilienceContextOut:
    zone_ids = ["zone-a", "zone-b", "zone-c", "zone-d"]
    zones = [
        _zone_assessment(
            zid,
            dependency=(dependency_zone is not None and zid == dependency_zone),
        )
        for zid in zone_ids
    ]
    corridor = ResilienceAssessmentOut(
        scope=ResilienceScope.CORRIDOR,
        zone_id=None,
        utility_kind="multi",
        overall_posture="none",
        overall_severity="none",
        drivers=[
            ResilienceDriverOut(
                source="weather",
                severity="none",
                explanation="Weather none",
                evidence={},
            ),
            ResilienceDriverOut(
                source="environment",
                severity="none",
                explanation="Environment none",
                evidence={},
            ),
        ],
        evidence=[],
        assessed_at=datetime.now(timezone.utc),
        forecast_hours=24,
        inputs_available=ResilienceInputsAvailabilityOut(
            weather_available=True,
            environment_available=True,
            scenario_available=True,
            assets_available=True,
            dependencies_available=True,
        ),
        inputs_stale=False,
        note="test",
    )
    return ResilienceContextOut(
        utility_kind="multi",
        assessed_at=datetime.now(timezone.utc),
        forecast_hours=24,
        corridor=corridor,
        zones=zones,
        note="test context",
    )


def _water_zone(zone_id: str, *, health: float, degraded: int = 0) -> ZoneWaterSummaryOut:
    return ZoneWaterSummaryOut(
        zone_id=zone_id,
        zone_name=zone_id.upper(),
        asset_count=2,
        average_health=health,
        degraded_assets=degraded,
    )


def _cond_zone(
    cls: type,
    zone_id: str,
    *,
    condition: str,
) -> object:
    return cls(
        zone_id=zone_id,
        zone_name=zone_id.upper(),
        asset_count=2,
        overall_condition=condition,
        average_health=90.0 if condition == "healthy" else 40.0,
    )


def _dashboards(
    *,
    power_zone_a_condition: str = "healthy",
    road_zone_a_condition: str = "healthy",
    buildings_zone_a_condition: str = "healthy",
    renewables_zone_a_condition: str = "healthy",
    airport_zone_a_condition: str = "healthy",
    rail_zone_a_condition: str = "healthy",
    omit_gas_zone_b: bool = False,
) -> dict[str, object]:
    zone_ids = ["zone-a", "zone-b", "zone-c", "zone-d"]
    water = WaterDashboardOut(
        overall_health=95.0,
        critical_assets=0,
        active_alerts=0,
        zone_summary=[_water_zone(z, health=95.0) for z in zone_ids],
        asset_count=8,
        api_status="healthy",
    )
    power_zones = [
        _cond_zone(
            ZonePowerSummaryOut,
            z,
            condition=power_zone_a_condition if z == "zone-a" else "healthy",
        )
        for z in zone_ids
    ]
    power = PowerDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=power_zones,
        asset_count=8,
        api_status="healthy",
    )
    gas_ids = [z for z in zone_ids if not (omit_gas_zone_b and z == "zone-b")]
    gas = GasDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(ZoneGasSummaryOut, z, condition="healthy") for z in gas_ids
        ],
        asset_count=len(gas_ids) * 2,
        api_status="healthy",
    )
    communications = CommunicationsDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(ZoneCommunicationsSummaryOut, z, condition="healthy")
            for z in zone_ids
        ],
        asset_count=8,
        api_status="healthy",
    )
    road = RoadDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(
                ZoneRoadSummaryOut,
                z,
                condition=road_zone_a_condition if z == "zone-a" else "healthy",
            )
            for z in zone_ids
        ],
        asset_count=8,
        api_status="healthy",
    )
    buildings = BuildingsDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(
                ZoneBuildingsSummaryOut,
                z,
                condition=buildings_zone_a_condition if z == "zone-a" else "healthy",
            )
            for z in zone_ids
        ],
        asset_count=16,
        api_status="healthy",
    )
    renewables = RenewablesDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(
                ZoneRenewablesSummaryOut,
                z,
                condition=renewables_zone_a_condition if z == "zone-a" else "healthy",
            )
            for z in zone_ids
        ],
        asset_count=12,
        api_status="healthy",
    )
    airport = AirportDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(
                ZoneAirportSummaryOut,
                z,
                condition=airport_zone_a_condition if z == "zone-a" else "healthy",
            )
            for z in zone_ids
        ],
        asset_count=16,
        api_status="healthy",
    )
    rail = RailDashboardOut(
        overall_health=95.0,
        overall_condition="healthy",
        critical_assets=0,
        active_alerts=0,
        zone_summary=[
            _cond_zone(
                ZoneRailSummaryOut,
                z,
                condition=rail_zone_a_condition if z == "zone-a" else "healthy",
            )
            for z in zone_ids
        ],
        asset_count=12,
        api_status="healthy",
    )
    return {
        "water": water,
        "power": power,
        "gas": gas,
        "communications": communications,
        "road": road,
        "buildings": buildings,
        "renewables": renewables,
        "airport": airport,
        "rail": rail,
    }


class _Zone:
    def __init__(self, zone_id: str) -> None:
        self.id = zone_id
        self.name = zone_id.replace("-", " ").title()


def _diag(
    *,
    power_zone_a_condition: str = "healthy",
    road_zone_a_condition: str = "healthy",
    buildings_zone_a_condition: str = "healthy",
    renewables_zone_a_condition: str = "healthy",
    airport_zone_a_condition: str = "healthy",
    rail_zone_a_condition: str = "healthy",
    omit_gas_zone_b: bool = False,
    dependency_zone: str | None = "zone-a",
) -> object:
    dashes = _dashboards(
        power_zone_a_condition=power_zone_a_condition,
        road_zone_a_condition=road_zone_a_condition,
        buildings_zone_a_condition=buildings_zone_a_condition,
        renewables_zone_a_condition=renewables_zone_a_condition,
        airport_zone_a_condition=airport_zone_a_condition,
        rail_zone_a_condition=rail_zone_a_condition,
        omit_gas_zone_b=omit_gas_zone_b,
    )
    svc = ResilienceDiagnosticService(MagicMock())
    svc._dashboard.corridor_dashboard = lambda: _corridor()
    svc._dashboard.water_dashboard = lambda: dashes["water"]
    svc._dashboard.power_dashboard = lambda: dashes["power"]
    svc._dashboard.gas_dashboard = lambda: dashes["gas"]
    svc._dashboard.communications_dashboard = lambda: dashes["communications"]
    svc._dashboard.road_dashboard = lambda: dashes["road"]
    svc._dashboard.buildings_dashboard = lambda: dashes["buildings"]
    svc._dashboard.renewables_dashboard = lambda: dashes["renewables"]
    svc._dashboard.airport_dashboard = lambda: dashes["airport"]
    svc._dashboard.rail_dashboard = lambda: dashes["rail"]
    svc._resilience.get_context = lambda hours=24: _ctx(dependency_zone=dependency_zone)
    svc._alerts.list = lambda active_only=False: []
    svc._work_orders.list = lambda: []
    svc._assets.list = lambda utility_kind=None: []
    svc._zones.list = lambda corridor_id=None: [
        _Zone(z) for z in ("zone-a", "zone-b", "zone-c", "zone-d")
    ]
    return svc.get_diagnostic(hours=24)


def test_four_zones_present_with_six_utilities() -> None:
    diag = _diag()
    assert [z.zone_id for z in diag.zones] == [
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    ]
    for z in diag.zones:
        assert set(z.utility_postures) == {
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
        assert "road" in z.utility_postures
        assert "buildings" in z.utility_postures
        assert "renewables" in z.utility_postures
        assert "rail" in z.utility_postures
        assert z.operational_posture != "UNAVAILABLE"
        assert z.context_note and "zone-anchor" in z.context_note.lower()
        # Zone.health must not appear as a fabricated score field.
        assert not hasattr(z, "health") or getattr(z, "health", None) is None


def test_critical_utility_worsens_zone_posture() -> None:
    healthy = _diag(power_zone_a_condition="healthy")
    critical = _diag(power_zone_a_condition="critical")
    zone_a_h = next(z for z in healthy.zones if z.zone_id == "zone-a")
    zone_a_c = next(z for z in critical.zones if z.zone_id == "zone-a")
    assert zone_a_h.utility_postures["power"] == "HEALTHY"
    assert zone_a_c.utility_postures["power"] == "CRITICAL"
    assert zone_a_c.operational_posture == "CRITICAL"
    # Other zones remain healthy when only Zone A power is critical.
    zone_b = next(z for z in critical.zones if z.zone_id == "zone-b")
    assert zone_b.operational_posture == "HEALTHY"


def test_unavailable_utility_not_treated_as_healthy() -> None:
    diag = _diag(omit_gas_zone_b=True)
    zone_b = next(z for z in diag.zones if z.zone_id == "zone-b")
    assert zone_b.utility_postures["gas"] == "UNAVAILABLE"
    assert "gas" in zone_b.unavailable_utilities
    # Worst-of excludes UNAVAILABLE; remaining healthy utilities → HEALTHY.
    assert zone_b.operational_posture == "HEALTHY"
    assert zone_b.operational_posture != "UNAVAILABLE" or zone_b.unavailable_utilities == [
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
        "rail",
    ]


def test_road_included_in_zone_postures() -> None:
    diag = _diag(road_zone_a_condition="critical")
    zone_a = next(z for z in diag.zones if z.zone_id == "zone-a")
    assert zone_a.utility_postures["road"] == "CRITICAL"
    assert zone_a.operational_posture == "CRITICAL"


def test_buildings_included_in_zone_postures() -> None:
    diag = _diag(buildings_zone_a_condition="critical")
    zone_a = next(z for z in diag.zones if z.zone_id == "zone-a")
    assert zone_a.utility_postures["buildings"] == "CRITICAL"
    assert zone_a.operational_posture == "CRITICAL"


def test_renewables_included_in_zone_postures() -> None:
    diag = _diag(renewables_zone_a_condition="critical")
    zone_a = next(z for z in diag.zones if z.zone_id == "zone-a")
    assert zone_a.utility_postures["renewables"] == "CRITICAL"
    assert zone_a.operational_posture == "CRITICAL"


def test_airport_included_in_zone_postures() -> None:
    diag = _diag(airport_zone_a_condition="critical")
    zone_a = next(z for z in diag.zones if z.zone_id == "zone-a")
    assert zone_a.utility_postures["airport"] == "CRITICAL"
    assert zone_a.operational_posture == "CRITICAL"


def test_rail_included_in_zone_postures() -> None:
    diag = _diag(rail_zone_a_condition="critical")
    zone_a = next(z for z in diag.zones if z.zone_id == "zone-a")
    assert zone_a.utility_postures["rail"] == "CRITICAL"
    assert zone_a.operational_posture == "CRITICAL"


def test_dependency_zones_hint_when_exposure_exists() -> None:
    with_dep = _diag(dependency_zone="zone-a")
    without = _diag(dependency_zone=None)
    zone_a = next(z for z in with_dep.zones if z.zone_id == "zone-a")
    zone_b = next(z for z in with_dep.zones if z.zone_id == "zone-b")
    assert "zone-a" in zone_a.dependency_zones_hint
    assert zone_b.dependency_zones_hint == []
    zone_a_none = next(z for z in without.zones if z.zone_id == "zone-a")
    assert zone_a_none.dependency_zones_hint == []


def test_corridor_diagnostic_unchanged_with_zones_section() -> None:
    diag = _diag()
    assert diag.operational_posture == "HEALTHY"
    assert diag.overall_posture == "HEALTHY"
    assert diag.utilities_available == 9
    assert diag.utilities_unavailable == 0
    assert {s.id for s in diag.slices} >= {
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
    assert len(diag.zones) == 4
    assert "zone" in diag.note.lower()


def test_live_seed_exposes_four_zones() -> None:
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        zone_ids = {z.zone_id for z in diag.zones}
        assert {"zone-a", "zone-b", "zone-c", "zone-d"} <= zone_ids
        for z in diag.zones:
            assert "road" in z.utility_postures
            assert "buildings" in z.utility_postures
            assert "renewables" in z.utility_postures
            assert "airport" in z.utility_postures
            assert "rail" in z.utility_postures
            assert z.operational_posture in {
                "HEALTHY",
                "STABLE",
                "AT RISK",
                "CRITICAL",
                "UNAVAILABLE",
            }
    finally:
        db.close()
