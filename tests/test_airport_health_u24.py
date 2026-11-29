"""U3.4 — Airport rule-based health / condition assessment."""

from __future__ import annotations

import ast
from pathlib import Path

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset
from app.services.airport_service import AirportService
from app.simulator.airport.asset_simulator import AirportAssetSimulator
from app.simulator.airport.scenarios import AirportScenarioMode
from app.utilities.airport import health as airport_health

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "airport" / "health.py"
)

_CONDITION_RANK = {
    "healthy": 0,
    "warning": 1,
    "high_risk": 2,
    "critical": 3,
    "unavailable": 4,
}


def _lighting_nominals() -> dict[str, float]:
    return {"nominal_power_draw_kw": 25.0}


def _fuel_nominals() -> dict[str, float]:
    return {
        "nominal_power_draw_kw": 20.0,
        "nominal_fuel_level_pct": 70.0,
    }


def _hvac_nominals() -> dict[str, float]:
    return {
        "nominal_power_draw_kw": 120.0,
        "nominal_space_temp_c": 24.0,
        "nominal_hvac_load_pct": 55.0,
    }


def _drainage_nominals() -> dict[str, float]:
    return {
        "nominal_power_draw_kw": 8.0,
        "nominal_drainage_level_pct": 35.0,
    }


def _healthy_lighting() -> dict[str, float]:
    return {"power_draw_kw": 25.0, "lighting_ok": 1.0}


def _healthy_fuel() -> dict[str, float]:
    return {
        "power_draw_kw": 20.0,
        "fuel_level_pct": 70.0,
        "fuel_system_ok": 1.0,
    }


def _healthy_hvac() -> dict[str, float]:
    return {
        "power_draw_kw": 120.0,
        "space_temp_c": 24.0,
        "hvac_load_pct": 55.0,
    }


def _healthy_drainage() -> dict[str, float]:
    return {
        "power_draw_kw": 8.0,
        "drainage_level_pct": 35.0,
        "pump_online": 1.0,
    }


def test_healthy_nominals_all_types() -> None:
    cases = [
        ("RWY-A-01", "airfield_lighting", _healthy_lighting(), _lighting_nominals()),
        ("FUEL-A-01", "fuel_farm", _healthy_fuel(), _fuel_nominals()),
        ("TRM-A-01", "terminal_hvac", _healthy_hvac(), _hvac_nominals()),
        ("APR-A-01", "apron_drainage", _healthy_drainage(), _drainage_nominals()),
    ]
    for asset_id, asset_type, metrics, nominals in cases:
        result = airport_health.evaluate_asset_condition(
            asset_id=asset_id,
            zone_id="zone-a",
            asset_type=asset_type,
            metrics=metrics,
            nominals=nominals,
        )
        assert result.condition == "healthy", asset_id
        assert result.alert_codes == [], asset_id
        assert result.utility_kind == "airport"
        assert result.assessment_kind == "rule_based_condition_assessment"
        assert result.health_score >= 90.0
        assert "ml" not in result.assessment_kind.lower()


def test_lighting_offline_unavailable_dominates() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="RWY-A-01",
        zone_id="zone-a",
        asset_type="airfield_lighting",
        metrics={"power_draw_kw": 25.0, "lighting_ok": 0.0},
        nominals=_lighting_nominals(),
    )
    assert result.condition == "unavailable"
    assert "lighting_offline" in result.alert_codes


def test_fuel_system_offline_dominates_severe_fuel() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics={
            "power_draw_kw": 20.0,
            "fuel_level_pct": 20.0,  # severe shortfall
            "fuel_system_ok": 0.0,
        },
        nominals=_fuel_nominals(),
    )
    assert result.condition == "unavailable"
    assert "fuel_system_offline" in result.alert_codes


def test_pump_offline_unavailable() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="APR-A-01",
        zone_id="zone-a",
        asset_type="apron_drainage",
        metrics={
            "power_draw_kw": 8.0,
            "drainage_level_pct": 35.0,
            "pump_online": 0.0,
        },
        nominals=_drainage_nominals(),
    )
    assert result.condition == "unavailable"
    assert "pump_offline" in result.alert_codes


def test_fuel_level_bands() -> None:
    warn = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics={
            "power_draw_kw": 20.0,
            "fuel_level_pct": 70.0 * 0.88,  # 12% shortfall
            "fuel_system_ok": 1.0,
        },
        nominals=_fuel_nominals(),
    )
    assert warn.condition == "warning"
    assert "fuel_level_elevated" in warn.alert_codes

    high = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics={
            "power_draw_kw": 20.0,
            "fuel_level_pct": 70.0 * 0.75,  # 25% shortfall
            "fuel_system_ok": 1.0,
        },
        nominals=_fuel_nominals(),
    )
    assert high.condition == "high_risk"
    assert "fuel_level_high" in high.alert_codes

    crit = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics={
            "power_draw_kw": 20.0,
            "fuel_level_pct": 70.0 * 0.55,  # 45% shortfall
            "fuel_system_ok": 1.0,
        },
        nominals=_fuel_nominals(),
    )
    assert crit.condition == "critical"
    assert "fuel_level_critical" in crit.alert_codes


def test_hvac_and_drainage_continuous_bands() -> None:
    hvac = airport_health.evaluate_asset_condition(
        asset_id="TRM-A-01",
        zone_id="zone-a",
        asset_type="terminal_hvac",
        metrics={
            "power_draw_kw": 120.0,
            "space_temp_c": 24.0,
            "hvac_load_pct": 55.0 * 1.30,  # 30% overshoot → high
        },
        nominals=_hvac_nominals(),
    )
    assert hvac.condition == "high_risk"
    assert "hvac_load_high" in hvac.alert_codes

    drain = airport_health.evaluate_asset_condition(
        asset_id="APR-A-01",
        zone_id="zone-a",
        asset_type="apron_drainage",
        metrics={
            "power_draw_kw": 8.0,
            "drainage_level_pct": 35.0 * 1.60,  # 60% overshoot → critical
            "pump_online": 1.0,
        },
        nominals=_drainage_nominals(),
    )
    assert drain.condition == "critical"
    assert "drainage_level_critical" in drain.alert_codes


def test_space_temp_critical() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="TRM-A-01",
        zone_id="zone-a",
        asset_type="terminal_hvac",
        metrics={
            "power_draw_kw": 120.0,
            "space_temp_c": 35.0,
            "hvac_load_pct": 55.0,
        },
        nominals=_hvac_nominals(),
    )
    assert result.condition == "critical"
    assert "space_temp_critical" in result.alert_codes


def test_no_telemetry_unavailable() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="RWY-A-01",
        zone_id="zone-a",
        asset_type="airfield_lighting",
        metrics={},
        nominals=_lighting_nominals(),
    )
    assert result.condition == "unavailable"


def test_zone_id_not_used_as_decision_input() -> None:
    metrics = {
        "power_draw_kw": 20.0,
        "fuel_level_pct": 70.0 * 0.75,
        "fuel_system_ok": 1.0,
    }
    nominals = _fuel_nominals()
    a = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics=metrics,
        nominals=nominals,
    )
    d = airport_health.evaluate_asset_condition(
        asset_id="FUEL-D-01",
        zone_id="zone-d",
        asset_type="fuel_farm",
        metrics=metrics,
        nominals=nominals,
    )
    assert a.condition == d.condition == "high_risk"
    assert a.alert_codes == d.alert_codes


def test_health_module_imports_no_weather_or_env() -> None:
    """Architecture lock: health.py must not import weather/env stacks."""
    source = _HEALTH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_substr = (
        "weather",
        "open_meteo",
        "environment",
        "aqi",
        "WeatherService",
        "OpenMeteo",
        "scenario",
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


def test_sim_tick_updates_asset_health_condition() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=42, mode=AirportScenarioMode.NORMAL, weather_enabled=False
        )
        for _ in range(3):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "airport").all()
        assert len(assets) == 16
        for asset in assets:
            profile = dict(asset.profile or {})
            assert profile.get("assessment_kind") == "rule_based_condition_assessment"
            assert profile.get("condition") in {
                "healthy",
                "warning",
                "high_risk",
                "critical",
                "unavailable",
            }
            assert isinstance(asset.health, float)
            assert 0.0 <= float(asset.health) <= 100.0
            assert "condition_alert_codes" in profile
    finally:
        db.close()


def test_service_evaluate_condition_persists_profile() -> None:
    seed_all()
    db = SessionLocal()
    try:
        from datetime import datetime, timezone

        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.domain.models import Telemetry
        from app.services.telemetry_service import TelemetryService

        db.query(Telemetry).filter(
            Telemetry.sensor_id == "SNS-RWY-A-01-lighting_ok"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="RWY-A-01",
            metric_key="lighting_ok",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="lighting_ok",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="airport",
            commit=True,
            evaluate_airport=True,
        )

        asset = db.get(Asset, "RWY-A-01")
        assert asset is not None
        assert dict(asset.profile or {}).get("condition") == "unavailable"
        assert "lighting_offline" in (
            dict(asset.profile or {}).get("condition_alert_codes") or []
        )
        assert AirportService is not None
    finally:
        db.close()


def test_mixed_sim_zone_cd_worse_than_ab_on_average() -> None:
    """Soft assert: after enough mixed ticks, C/D trend harsher than A/B."""
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=42, mode=AirportScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(18):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "airport").all()

        def zone_mean_rank(zone_id: str) -> float:
            ranks = [
                _CONDITION_RANK.get(
                    str(dict(a.profile or {}).get("condition") or "healthy"), 0
                )
                for a in assets
                if a.zone_id == zone_id
            ]
            assert ranks
            return sum(ranks) / len(ranks)

        rank_ab = (zone_mean_rank("zone-a") + zone_mean_rank("zone-b")) / 2.0
        rank_cd = (zone_mean_rank("zone-c") + zone_mean_rank("zone-d")) / 2.0
        assert rank_cd > rank_ab

        mean_health = {
            z: sum(float(a.health) for a in assets if a.zone_id == z)
            / max(1, sum(1 for a in assets if a.zone_id == z))
            for z in ("zone-a", "zone-b", "zone-c", "zone-d")
        }
        assert (mean_health["zone-c"] + mean_health["zone-d"]) / 2.0 < (
            mean_health["zone-a"] + mean_health["zone-b"]
        ) / 2.0
    finally:
        db.close()


def test_power_draw_elevated_warning() -> None:
    result = airport_health.evaluate_asset_condition(
        asset_id="RWY-A-01",
        zone_id="zone-a",
        asset_type="airfield_lighting",
        metrics={
            "power_draw_kw": 25.0 * 1.15,  # 15% deviation
            "lighting_ok": 1.0,
        },
        nominals=_lighting_nominals(),
    )
    assert result.condition == "warning"
    assert "power_draw_elevated" in result.alert_codes
