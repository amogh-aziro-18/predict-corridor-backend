"""Stage 8.1 — Corridor resilience aggregation semantic cleanup."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from app.api.schemas.dashboard import (
    CorridorDashboardOut,
    CorridorDependencyExposureOut,
    CorridorUtilityPostureOut,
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
from app.services.dashboard_service import DashboardService, compose_corridor_posture
from app.services.resilience_assessment_service import ResilienceAssessmentService
from app.services.resilience_diagnostic_service import (
    ResilienceDiagnosticService,
    _context_posture_from_driver,
    _worst,
)


def _util(
    name: str,
    posture: str,
    *,
    health: float | None = 90.0,
    available: bool | None = None,
) -> CorridorUtilityPostureOut:
    avail = available if available is not None else posture != "UNAVAILABLE"
    return CorridorUtilityPostureOut(
        utility=name,
        available=avail,
        posture=posture,
        overall_health=health if avail else None,
        overall_condition="healthy" if posture == "HEALTHY" else posture.lower(),
        asset_count=2,
        critical_assets=1 if posture == "CRITICAL" else 0,
        active_alerts=0,
        api_status="healthy" if avail else "insufficient_data",
    )


def _corridor(utilities: list[CorridorUtilityPostureOut]) -> CorridorDashboardOut:
    postures = [u.posture for u in utilities]
    overall = compose_corridor_posture(postures)
    return CorridorDashboardOut(
        overall_posture=overall,
        utilities=utilities,
        drivers=[
            f"{u.utility} posture {u.posture}"
            for u in utilities
            if u.posture != "HEALTHY"
        ],
        explanation="test corridor",
        dependency_exposure=CorridorDependencyExposureOut(available=False),
        evaluated_at=datetime.now(timezone.utc),
        total_assets=sum(u.asset_count for u in utilities),
        total_critical_assets=sum(u.critical_assets for u in utilities),
        total_active_alerts=sum(u.active_alerts for u in utilities),
    )


def _ctx(
    *,
    weather_severity: str | None = "none",
    env_severity: str | None = "none",
    weather_available: bool | None = None,
    env_available: bool | None = None,
    overall_posture: str = "critical",
    dependency: bool = False,
) -> ResilienceContextOut:
    drivers: list[ResilienceDriverOut] = []
    if weather_severity is not None:
        drivers.append(
            ResilienceDriverOut(
                source="weather",
                severity=weather_severity,
                explanation=f"Weather severity {weather_severity}",
                evidence={},
            )
        )
    if env_severity is not None:
        drivers.append(
            ResilienceDriverOut(
                source="environment",
                severity=env_severity,
                explanation=f"Environment severity {env_severity}",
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
                    "source_asset_ids": ["FDR-A-01"],
                    "affected_utilities": ["road"],
                    "affected_zones": ["zone-a"],
                    "affected_asset_ids": ["RD-A-01"],
                    "exposures": [
                        {
                            "source_asset_id": "FDR-A-01",
                            "source_utility": "power",
                            "source_zone": "zone-a",
                            "condition": "critical",
                            "affected_assets": [
                                {
                                    "asset_id": "RD-A-01",
                                    "utility": "road",
                                    "zone": "zone-a",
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
    w_avail = weather_available if weather_available is not None else weather_severity is not None
    e_avail = env_available if env_available is not None else env_severity is not None
    corridor = ResilienceAssessmentOut(
        scope=ResilienceScope.CORRIDOR,
        zone_id=None,
        utility_kind="multi",
        overall_posture=overall_posture,
        overall_severity=overall_posture,
        drivers=drivers,
        evidence=[],
        assessed_at=datetime.now(timezone.utc),
        forecast_hours=24,
        inputs_available=ResilienceInputsAvailabilityOut(
            weather_available=w_avail,
            environment_available=e_avail,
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
        zones=[],
        note="test context",
    )


def _diag_with(
    corridor: CorridorDashboardOut,
    ctx: ResilienceContextOut,
) -> object:
    db = MagicMock()
    svc = ResilienceDiagnosticService(db)
    # Empty ops lists so Operations slice is HEALTHY and cannot confuse assertions.
    with (
        patch.object(DashboardService, "corridor_dashboard", return_value=corridor),
        patch.object(ResilienceAssessmentService, "get_context", return_value=ctx),
        patch.object(svc._alerts, "list", return_value=[]),
        patch.object(svc._work_orders, "list", return_value=[]),
        patch.object(svc._assets, "list", return_value=[]),
    ):
        # Bind patched methods onto the instance's services
        svc._dashboard.corridor_dashboard = lambda: corridor
        svc._resilience.get_context = lambda hours=24: ctx
        # Stage 8.4 zone rows exercised separately — keep corridor Stage 8.1 focused.
        svc._compose_zone_diagnostics = lambda resilience_ctx=None: []
        return svc.get_diagnostic(hours=24)


def test_context_posture_never_uses_assessment_overall() -> None:
    assert _context_posture_from_driver(None, inputs_available=False) == "UNAVAILABLE"
    assert _context_posture_from_driver(None, inputs_available=True) == "STABLE"
    driver = ResilienceDriverOut(
        source="weather", severity="critical", explanation="storm", evidence={}
    )
    assert _context_posture_from_driver(driver, inputs_available=True) == "CRITICAL"
    assert _worst("HEALTHY", "UNAVAILABLE") == "HEALTHY"
    assert _worst("UNAVAILABLE", "UNAVAILABLE") == "UNAVAILABLE"


def test_six_utilities_compose_operational_posture() -> None:
    corridor = _corridor(
        [
            _util("water", "HEALTHY"),
            _util("power", "STABLE"),
            _util("gas", "HEALTHY"),
            _util("communications", "HEALTHY"),
            _util("road", "HEALTHY"),
            _util("buildings", "HEALTHY"),
            _util("renewables", "HEALTHY"),
            _util("airport", "HEALTHY"),
            _util("rail", "HEALTHY"),
        ]
    )
    assert corridor.overall_posture == "STABLE"
    diag = _diag_with(corridor, _ctx(weather_severity="none", env_severity="none"))
    assert diag.operational_posture == "STABLE"
    assert {s.id for s in diag.slices} >= {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
    }
    assert diag.utilities_available == 9
    assert diag.utilities_unavailable == 0
    assert "worst of operational" in diag.why.lower()


def test_critical_utility_drives_overall_via_operational() -> None:
    corridor = _corridor(
        [
            _util("water", "HEALTHY"),
            _util("power", "CRITICAL"),
            _util("gas", "HEALTHY"),
            _util("communications", "HEALTHY"),
            _util("road", "HEALTHY"),
            _util("buildings", "HEALTHY"),
            _util("renewables", "HEALTHY"),
            _util("airport", "HEALTHY"),
            _util("rail", "HEALTHY"),
        ]
    )
    assert corridor.overall_posture == "CRITICAL"
    # Assessment overall is "critical" but weather/env are none — must not matter for weather.
    diag = _diag_with(
        corridor,
        _ctx(
            weather_severity="none",
            env_severity="none",
            overall_posture="none",
        ),
    )
    assert diag.operational_posture == "CRITICAL"
    assert diag.overall_posture == "CRITICAL"
    assert next(s for s in diag.slices if s.id == "power").posture == "CRITICAL"


def test_unavailable_utility_excluded_not_healthy() -> None:
    corridor = _corridor(
        [
            _util("water", "HEALTHY"),
            _util("power", "HEALTHY"),
            _util("gas", "UNAVAILABLE", health=None),
            _util("communications", "HEALTHY"),
            _util("road", "HEALTHY"),
            _util("buildings", "HEALTHY"),
            _util("renewables", "HEALTHY"),
            _util("airport", "HEALTHY"),
            _util("rail", "HEALTHY"),
        ]
    )
    assert corridor.overall_posture == "HEALTHY"
    diag = _diag_with(corridor, _ctx(weather_severity="none", env_severity="none"))
    assert diag.operational_posture == "HEALTHY"
    assert diag.overall_posture in {"HEALTHY", "STABLE"}  # env/weather none → HEALTHY
    assert diag.utilities_available == 8
    assert diag.utilities_unavailable == 1
    gas = next(s for s in diag.slices if s.id == "gas")
    assert gas.posture == "UNAVAILABLE"
    assert gas.posture != "HEALTHY"
    assert "unavailable" in diag.note.lower() or "unavailable" in diag.why.lower()


def test_missing_weather_not_fallback_to_assessment_overall() -> None:
    corridor = _corridor(
        [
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
    )
    # Assessment overall is critical, but weather driver missing → UNAVAILABLE weather,
    # not CRITICAL weather fabricated from assessment.
    ctx = _ctx(
        weather_severity=None,
        env_severity="none",
        weather_available=False,
        env_available=True,
        overall_posture="critical",
    )
    diag = _diag_with(corridor, ctx)
    assert diag.weather_context_posture == "UNAVAILABLE"
    weather = next(s for s in diag.slices if s.id == "weather")
    assert weather.posture == "UNAVAILABLE"
    assert "not substituted" in weather.summary.lower()
    # Overall should remain HEALTHY from ops+env (none→HEALTHY), not CRITICAL from assessment.
    assert diag.overall_posture == "HEALTHY"
    assert diag.operational_posture == "HEALTHY"


def test_weather_env_affect_overall_without_mutating_utility_health() -> None:
    corridor = _corridor(
        [
            _util("water", "HEALTHY", health=95.0),
            _util("power", "HEALTHY", health=92.0),
            _util("gas", "HEALTHY", health=91.0),
            _util("communications", "HEALTHY", health=93.0),
            _util("road", "HEALTHY", health=94.0),
            _util("buildings", "HEALTHY", health=96.0),
            _util("renewables", "HEALTHY", health=97.0),
            _util("airport", "HEALTHY", health=96.0),
            _util("rail", "HEALTHY", health=95.0),
        ]
    )
    diag = _diag_with(
        corridor,
        _ctx(weather_severity="critical", env_severity="none", overall_posture="none"),
    )
    assert diag.weather_context_posture == "CRITICAL"
    assert diag.overall_posture == "CRITICAL"
    for uid in (
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
    ):
        s = next(x for x in diag.slices if x.id == uid)
        assert s.posture == "HEALTHY"
        assert s.metrics.get("health") is not None
        assert float(s.metrics["health"]) >= 90.0


def test_operations_and_dependency_separate_from_overall() -> None:
    corridor = _corridor(
        [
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
    )
    diag = _diag_with(
        corridor,
        _ctx(
            weather_severity="none",
            env_severity="none",
            overall_posture="critical",
            dependency=True,
        ),
    )
    ops = next(s for s in diag.slices if s.id == "operations")
    assert ops.metrics.get("contributes_to_overall_posture") is False
    # No alerts → HEALTHY ops; overall still HEALTHY (ops not in _worst).
    assert diag.overall_posture == "HEALTHY"
    assert ops.posture == "HEALTHY"

    dep = next(s for s in diag.slices if s.id == "dependency_exposure")
    assert dep.metrics.get("contributes_to_overall_posture") is False
    assert dep.metrics.get("illustrative_poc") is True
    assert dep.metrics.get("hypothetical") is True
    evidence = " ".join(dep.evidence).lower()
    assert "illustrative" in evidence or "poc" in evidence
    assert "dependent-only" in evidence or "power → road" in evidence or "buildings" in evidence
    note = str(dep.metrics.get("assumption_note") or "").lower()
    assert "not verified" in note or "illustrative" in note


def test_stage72_road_slice_and_api_contract_live() -> None:
    """Regression: Road + Buildings + Renewables slices; nine utilities on live diagnostic."""
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        ids = {s.id for s in diag.slices}
        assert {
            "water",
            "power",
            "gas",
            "communications",
            "road",
            "buildings",
            "renewables",
        }.issubset(ids)
        road = next(s for s in diag.slices if s.id == "road")
        assert road.metrics.get("utility_kind") == "road"
        assert diag.utilities_available is not None
        assert diag.utilities_unavailable is not None
        assert diag.utilities_available + diag.utilities_unavailable == 9
        assert "worst of" in diag.note.lower() or "worst of" in diag.why.lower()
        assert "do not mutate" in diag.note.lower()
        ops = next(s for s in diag.slices if s.id == "operations")
        assert ops.metrics.get("contributes_to_overall_posture") is False
    finally:
        db.close()
