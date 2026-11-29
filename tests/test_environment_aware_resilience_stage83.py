"""Stage 8.3 — Environment-aware resilience diagnostic evidence."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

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
from app.services.recommendation_service import _infer_recommendation_source
from app.services.resilience_diagnostic_service import (
    ResilienceDiagnosticService,
    _environmental_context_from_driver,
    _worst,
)


def _util(name: str, posture: str, *, health: float = 95.0) -> CorridorUtilityPostureOut:
    avail = posture != "UNAVAILABLE"
    return CorridorUtilityPostureOut(
        utility=name,
        available=avail,
        posture=posture,
        overall_health=health if avail else None,
        overall_condition="healthy" if posture == "HEALTHY" else posture.lower(),
        asset_count=2,
        critical_assets=0,
        active_alerts=0,
        api_status="healthy" if avail else "insufficient_data",
    )


def _corridor(postures: dict[str, str]) -> CorridorDashboardOut:
    utilities = [_util(k, v) for k, v in postures.items()]
    from app.services.dashboard_service import compose_corridor_posture

    return CorridorDashboardOut(
        overall_posture=compose_corridor_posture([u.posture for u in utilities]),
        utilities=utilities,
        drivers=[],
        explanation="test",
        dependency_exposure=CorridorDependencyExposureOut(available=False),
        evaluated_at=datetime.now(timezone.utc),
        total_assets=10,
        total_critical_assets=0,
        total_active_alerts=0,
    )


def _ctx(
    *,
    weather: ResilienceDriverOut | None,
    env: ResilienceDriverOut | None,
    weather_available: bool,
    env_available: bool,
    inputs_stale: bool = False,
) -> ResilienceContextOut:
    drivers = [d for d in (weather, env) if d is not None]
    return ResilienceContextOut(
        utility_kind="multi",
        assessed_at=datetime.now(timezone.utc),
        forecast_hours=24,
        corridor=ResilienceAssessmentOut(
            scope=ResilienceScope.CORRIDOR,
            zone_id=None,
            utility_kind="multi",
            overall_posture="critical",
            overall_severity="critical",
            drivers=drivers,
            evidence=[],
            assessed_at=datetime.now(timezone.utc),
            forecast_hours=24,
            inputs_available=ResilienceInputsAvailabilityOut(
                weather_available=weather_available,
                environment_available=env_available,
                scenario_available=True,
                assets_available=True,
            ),
            inputs_stale=inputs_stale,
            note="test",
        ),
        zones=[],
        note="test",
    )


def _diag(corridor: CorridorDashboardOut, ctx: ResilienceContextOut):
    svc = ResilienceDiagnosticService(MagicMock())
    svc._dashboard.corridor_dashboard = lambda: corridor
    svc._resilience.get_context = lambda hours=24: ctx
    svc._alerts.list = lambda active_only=False: []
    svc._work_orders.list = lambda: []
    svc._assets.list = lambda utility_kind=None: []
    # Stage 8.4 zone rows exercised in dedicated tests.
    svc._compose_zone_diagnostics = lambda resilience_ctx=None: []
    return svc.get_diagnostic(hours=24)


def test_helper_exposes_stale_and_current_forecast_split() -> None:
    driver = ResilienceDriverOut(
        source="weather",
        severity="high",
        explanation="Weather impact overall severity high (current, forecast).",
        evidence={
            "stale": True,
            "provider": "open-meteo",
            "cache_status": "stale",
            "observation_kinds": ["current", "forecast"],
            "signal_summary": [
                {"signal_type": "precipitation", "severity": "high", "observation_kind": "current"},
                {"signal_type": "wind", "severity": "medium", "observation_kind": "forecast"},
                {"signal_type": "temperature", "severity": "low", "observation_kind": "forecast"},
            ],
            "signal_count": 3,
        },
    )
    metrics, evidence = _environmental_context_from_driver(
        driver, inputs_available=True, domain="weather"
    )
    assert metrics["available"] is True
    assert metrics["stale"] is True
    assert metrics["freshness"] == "stale"
    assert metrics["current_signal_count"] == 1
    assert metrics["forecast_signal_count"] == 2
    assert set(metrics["observation_kinds"]) == {"current", "forecast"}
    assert len(metrics["top_signal_summaries"]) == 3
    assert metrics["mutates_utility_health"] is False
    assert any("current" in e and "forecast" in e for e in evidence)
    assert any("centroid" in e.lower() for e in evidence)


def test_helper_unavailable_does_not_fabricate_counts() -> None:
    metrics, evidence = _environmental_context_from_driver(
        None, inputs_available=False, domain="environment"
    )
    assert metrics["available"] is False
    assert metrics["freshness"] == "unavailable"
    assert "current_signal_count" not in metrics
    assert "forecast_signal_count" not in metrics
    assert "top_signal_summaries" not in metrics
    assert any("unavailable" in e.lower() for e in evidence)


def test_weather_stale_slice_and_env_unavailable() -> None:
    weather = ResilienceDriverOut(
        source="weather",
        severity="medium",
        explanation="Weather impact overall severity medium; input stale.",
        evidence={
            "stale": True,
            "signal_summary": [
                {
                    "signal_type": "precipitation",
                    "severity": "medium",
                    "observation_kind": "current",
                }
            ],
            "observation_kinds": ["current"],
            "signal_count": 1,
        },
    )
    corridor = _corridor(
        {
            "water": "HEALTHY",
            "power": "HEALTHY",
            "gas": "HEALTHY",
            "communications": "HEALTHY",
            "road": "HEALTHY",
        }
    )
    diag = _diag(
        corridor,
        _ctx(
            weather=weather,
            env=None,
            weather_available=True,
            env_available=False,
            inputs_stale=True,
        ),
    )
    w = next(s for s in diag.slices if s.id == "weather")
    e = next(s for s in diag.slices if s.id == "environment")
    assert w.metrics["stale"] is True
    assert w.metrics["freshness"] == "stale"
    assert w.metrics["current_signal_count"] == 1
    assert w.metrics["forecast_signal_count"] == 0
    assert e.posture == "UNAVAILABLE"
    assert e.metrics["available"] is False
    assert e.metrics.get("current_signal_count") is None
    assert "do not mutate" in diag.note.lower() or "centroid" in diag.note.lower()


def test_env_context_affects_overall_without_changing_utility_health() -> None:
    weather = ResilienceDriverOut(
        source="weather",
        severity="critical",
        explanation="Weather impact overall severity critical (forecast).",
        evidence={
            "stale": False,
            "signal_summary": [
                {
                    "signal_type": "wind",
                    "severity": "critical",
                    "observation_kind": "forecast",
                }
            ],
            "observation_kinds": ["forecast"],
        },
    )
    corridor = _corridor(
        {
            "water": "HEALTHY",
            "power": "HEALTHY",
            "gas": "HEALTHY",
            "communications": "HEALTHY",
            "road": "HEALTHY",
        }
    )
    diag = _diag(
        corridor,
        _ctx(weather=weather, env=None, weather_available=True, env_available=False),
    )
    assert diag.operational_posture == "HEALTHY"
    assert diag.weather_context_posture == "CRITICAL"
    assert diag.overall_posture == "CRITICAL"
    assert _worst("HEALTHY", "CRITICAL", "UNAVAILABLE") == "CRITICAL"
    road = next(s for s in diag.slices if s.id == "road")
    assert road.posture == "HEALTHY"
    assert road.metrics.get("health") == 95.0
    assert road.metrics.get("utility_kind") == "road"
    for uid in ("water", "power", "gas", "communications"):
        assert next(s for s in diag.slices if s.id == uid).posture == "HEALTHY"


def test_recommendation_sources_unchanged() -> None:
    assert _infer_recommendation_source("weather_precip_current") == "weather"
    assert _infer_recommendation_source("environment_aqi_current") == "environment"
    assert _infer_recommendation_source("road_congestion_elevated") == "telemetry"
