"""U2.4 — Renewables rule-based health / condition assessment."""

from __future__ import annotations

import ast
from pathlib import Path

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset
from app.services.renewables_service import RenewablesService
from app.simulator.renewables.asset_simulator import RenewablesAssetSimulator
from app.simulator.renewables.scenarios import RenewablesScenarioMode
from app.utilities.renewables import health as renewables_health

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "renewables" / "health.py"
)

_CONDITION_RANK = {
    "healthy": 0,
    "warning": 1,
    "high_risk": 2,
    "critical": 3,
    "unavailable": 4,
}


def _inv_nominals() -> dict[str, float]:
    return {
        "nominal_active_power_kw": 750.0,
        "nominal_inverter_efficiency_pct": 96.0,
    }


def _solar_nominals() -> dict[str, float]:
    return {
        "nominal_active_power_kw": 250.0,
        "nominal_solar_irradiance_wm2": 800.0,
        "nominal_energy_today_kwh": 1200.0,
    }


def _wind_nominals() -> dict[str, float]:
    return {
        "nominal_active_power_kw": 500.0,
        "nominal_wind_speed_ms": 8.0,
        "nominal_energy_today_kwh": 2400.0,
    }


def _healthy_inverter() -> dict[str, float]:
    return {
        "active_power_kw": 750.0,
        "inverter_efficiency_pct": 96.0,
        "inverter_online": 1.0,
    }


def _healthy_solar() -> dict[str, float]:
    return {
        "active_power_kw": 250.0,
        "energy_today_kwh": 1200.0,
        "solar_irradiance_wm2": 800.0,
    }


def test_healthy_inverter_station() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics=_healthy_inverter(),
        nominals=_inv_nominals(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert result.utility_kind == "renewables"
    assert result.assessment_kind == "rule_based_condition_assessment"
    assert result.health_score >= 90.0
    assert "ml" not in result.assessment_kind.lower()


def test_healthy_solar_array() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="SOL-A-01",
        zone_id="zone-a",
        asset_type="solar_array",
        metrics=_healthy_solar(),
        nominals=_solar_nominals(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert result.health_score >= 90.0


def test_inverter_offline_unavailable_dominates() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics={
            "active_power_kw": 750.0,
            "inverter_efficiency_pct": 96.0,
            "inverter_online": 0.0,
        },
        nominals=_inv_nominals(),
    )
    assert result.condition == "unavailable"
    assert "inverter_offline" in result.alert_codes


def test_inverter_offline_dominates_severe_shortfall() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics={
            "active_power_kw": 100.0,  # severe shortfall
            "inverter_efficiency_pct": 70.0,
            "inverter_online": 0.0,
        },
        nominals=_inv_nominals(),
    )
    assert result.condition == "unavailable"
    assert "inverter_offline" in result.alert_codes


def test_severe_power_shortfall_critical() -> None:
    # Generation stress = under-production vs nominal (inverted vs Buildings overdraw).
    result = renewables_health.evaluate_asset_condition(
        asset_id="SOL-A-01",
        zone_id="zone-a",
        asset_type="solar_array",
        metrics={
            "active_power_kw": 250.0 * 0.55,  # 45% shortfall
            "energy_today_kwh": 1200.0,
            "solar_irradiance_wm2": 800.0,
        },
        nominals=_solar_nominals(),
    )
    assert result.condition == "critical"
    assert "active_power_critical" in result.alert_codes


def test_efficiency_bands() -> None:
    warn = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics={
            "active_power_kw": 750.0,
            "inverter_efficiency_pct": 93.5,  # 2.5 pts below 96
            "inverter_online": 1.0,
        },
        nominals=_inv_nominals(),
    )
    assert warn.condition == "warning"
    assert "inverter_efficiency_elevated" in warn.alert_codes

    high = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics={
            "active_power_kw": 750.0,
            "inverter_efficiency_pct": 91.5,  # 4.5 pts below
            "inverter_online": 1.0,
        },
        nominals=_inv_nominals(),
    )
    assert high.condition == "high_risk"
    assert "inverter_efficiency_high" in high.alert_codes

    crit = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics={
            "active_power_kw": 750.0,
            "inverter_efficiency_pct": 86.0,  # 10 pts below
            "inverter_online": 1.0,
        },
        nominals=_inv_nominals(),
    )
    assert crit.condition == "critical"
    assert "inverter_efficiency_critical" in crit.alert_codes


def test_energy_today_does_not_drive_harsh_condition() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="SOL-A-01",
        zone_id="zone-a",
        asset_type="solar_array",
        metrics={
            "active_power_kw": 250.0,
            "energy_today_kwh": 50.0,  # low counter — ignored
            "solar_irradiance_wm2": 800.0,
        },
        nominals=_solar_nominals(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []


def test_zone_id_not_used_as_decision_input() -> None:
    metrics = {
        "active_power_kw": 250.0 * 0.75,  # 25% shortfall → high
        "energy_today_kwh": 1200.0,
        "solar_irradiance_wm2": 800.0,
    }
    nominals = _solar_nominals()
    a = renewables_health.evaluate_asset_condition(
        asset_id="SOL-A-01",
        zone_id="zone-a",
        asset_type="solar_array",
        metrics=metrics,
        nominals=nominals,
    )
    d = renewables_health.evaluate_asset_condition(
        asset_id="SOL-D-01",
        zone_id="zone-d",
        asset_type="solar_array",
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
        sim = RenewablesAssetSimulator(
            db, seed=42, mode=RenewablesScenarioMode.NORMAL, weather_enabled=False
        )
        for _ in range(3):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()
        assert len(assets) == 12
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
            Telemetry.sensor_id == "SNS-INV-A-01-inverter_online"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="INV-A-01",
            metric_key="inverter_online",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="inverter_online",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="renewables",
            commit=True,
            evaluate_renewables=True,
        )

        asset = db.get(Asset, "INV-A-01")
        assert asset is not None
        assert dict(asset.profile or {}).get("condition") == "unavailable"
        assert "inverter_offline" in (
            dict(asset.profile or {}).get("condition_alert_codes") or []
        )
        assert RenewablesService is not None
    finally:
        db.close()


def test_mixed_sim_zone_d_worse_than_ab_on_average() -> None:
    """Soft assert: after enough mixed ticks, zone D trends harsher than A/B."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=42, mode=RenewablesScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(20):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()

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
        rank_d = zone_mean_rank("zone-d")
        assert rank_d > rank_ab

        mean_health = {
            z: sum(float(a.health) for a in assets if a.zone_id == z)
            / max(1, sum(1 for a in assets if a.zone_id == z))
            for z in ("zone-a", "zone-b", "zone-d")
        }
        assert mean_health["zone-d"] < (
            mean_health["zone-a"] + mean_health["zone-b"]
        ) / 2.0
    finally:
        db.close()


def test_wind_power_shortfall_warning() -> None:
    result = renewables_health.evaluate_asset_condition(
        asset_id="WT-A-01",
        zone_id="zone-a",
        asset_type="wind_turbine",
        metrics={
            "active_power_kw": 500.0 * 0.85,  # 15% shortfall
            "energy_today_kwh": 2400.0,
            "wind_speed_ms": 8.0,
        },
        nominals=_wind_nominals(),
    )
    assert result.condition == "warning"
    assert "active_power_elevated" in result.alert_codes
