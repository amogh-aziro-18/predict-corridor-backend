"""U3.3 — Airport simulator temporal telemetry + sticky discrete FSMs."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.errors import WeatherUnavailableError
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Telemetry
from app.simulator.airport.asset_simulator import (
    AirportAssetSimulator,
    _bias_from_current,
)
from app.simulator.airport.scenarios import (
    MIXED_ZONE_BEHAVIOR,
    AirportScenarioMode,
    ZoneAirportBehavior,
    resolve_zone_behavior,
)
from app.simulator.airport.telemetry_generator import (
    CATALOG_METRICS,
    FAULT_ENTER_INTENSITY,
    AirportTelemetryGenerator,
    DiscretePathState,
    WeatherBias,
)
from app.utilities.airport.metrics import AIRPORT_METRICS, ASSET_TYPE_METRICS
from app.utilities.airport.seed_catalog import AIRPORT_ASSET_IDS

# (2+3+3+3) × 4 zones = 44
EXPECTED_POINTS_PER_TICK = 44


def test_mixed_zone_behavior_mapping() -> None:
    assert (
        resolve_zone_behavior(AirportScenarioMode.MIXED, "zone-a")
        == ZoneAirportBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(AirportScenarioMode.MIXED, "zone-b")
        == ZoneAirportBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(AirportScenarioMode.MIXED, "zone-c")
        == ZoneAirportBehavior.DEGRADING
    )
    assert (
        resolve_zone_behavior(AirportScenarioMode.MIXED, "zone-d")
        == ZoneAirportBehavior.STRONG_DEGRADING
    )
    assert set(MIXED_ZONE_BEHAVIOR.keys()) == {"zone-a", "zone-b", "zone-c", "zone-d"}


def test_all_sixteen_seeded_airport_assets_simulate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=42, mode=AirportScenarioMode.NORMAL, weather_enabled=False
        )
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK

        assets = db.query(Asset).filter(Asset.utility_kind == "airport").all()
        assert {a.id for a in assets} == set(AIRPORT_ASSET_IDS)
        assert {a.zone_id for a in assets} == {
            "zone-a",
            "zone-b",
            "zone-c",
            "zone-d",
        }

        for asset in assets:
            expected = set(ASSET_TYPE_METRICS[asset.type])
            keys = {
                r.metric_key
                for r in db.query(Telemetry)
                .filter(Telemetry.sensor_id.like(f"SNS-{asset.id}-%"))
                .all()
            }
            assert expected <= keys
            assert keys <= set(AIRPORT_METRICS.keys())
    finally:
        db.close()


def test_only_airport_metric_keys_generated() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=7, mode=AirportScenarioMode.MIXED, weather_enabled=False
        )
        messages = sim.run_once_json()
        keys = {m["payload"]["metric_key"] for m in messages}
        assert keys == set(CATALOG_METRICS)
        assert len(messages) == EXPECTED_POINTS_PER_TICK
        forbidden = {"aqi", "rvr", "atc", "active_power_kw", "inverter_online"}
        assert keys.isdisjoint(forbidden)
    finally:
        db.close()


def test_normal_zones_keep_discretes_online_on_early_ticks() -> None:
    seed_all()
    db = SessionLocal()
    try:
        for sensor_id in (
            "SNS-RWY-A-01-lighting_ok",
            "SNS-FUEL-A-01-fuel_system_ok",
            "SNS-APR-A-01-pump_online",
        ):
            db.query(Telemetry).filter(Telemetry.sensor_id == sensor_id).delete(
                synchronize_session=False
            )
        db.commit()

        sim = AirportAssetSimulator(
            db, seed=42, mode=AirportScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(8):
            sim.persist_tick()

        for sensor_id in (
            "SNS-RWY-A-01-lighting_ok",
            "SNS-FUEL-A-01-fuel_system_ok",
            "SNS-APR-A-01-pump_online",
        ):
            rows = (
                db.query(Telemetry)
                .filter(Telemetry.sensor_id == sensor_id)
                .order_by(Telemetry.recorded_at.desc(), Telemetry.id.desc())
                .limit(8)
                .all()
            )
            assert len(rows) == 8
            assert all(float(r.value) == 1.0 for r in rows)

        assert sim.generator.zone_intensity("zone-a") == 0.0
        assert sim.generator.zone_intensity("zone-d") > sim.generator.zone_intensity(
            "zone-a"
        )
    finally:
        db.close()


def test_lighting_ok_does_not_randomly_flip_each_tick_in_normal() -> None:
    gen = AirportTelemetryGenerator(seed=99)
    ups: list[float] = []
    for _ in range(20):
        vals = gen.tick_metrics(
            asset_id="RWY-A-01",
            asset_type="airfield_lighting",
            zone_id="zone-a",
            behavior=ZoneAirportBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 25.0},
        )
        ups.append(vals["lighting_ok"])
    assert ups == [1.0] * 20
    assert gen.discrete_state("RWY-A-01", "lighting_ok") == DiscretePathState.OK


def test_discrete_sticky_fault_under_strong_degrading() -> None:
    gen = AirportTelemetryGenerator(seed=11)
    saw_fault = False
    for i in range(1, 40):
        intensity = min(1.0, FAULT_ENTER_INTENSITY + 0.01) if i >= 3 else min(1.0, 0.2 * i)
        gen.set_zone_intensity("zone-d", intensity)
        vals = gen.tick_metrics(
            asset_id="APR-D-01",
            asset_type="apron_drainage",
            zone_id="zone-d",
            behavior=ZoneAirportBehavior.STRONG_DEGRADING,
            intensity=gen.zone_intensity("zone-d"),
            baselines={"power_draw_kw": 9.0, "drainage_level_pct": 42.0},
        )
        if vals["pump_online"] == 0.0:
            saw_fault = True
            break
    assert saw_fault
    assert gen.discrete_state("APR-D-01", "pump_online") in {
        DiscretePathState.FAULT,
        DiscretePathState.RECOVERING,
    }


def test_degrading_mode_drifts_continuous_metrics() -> None:
    gen = AirportTelemetryGenerator(seed=11)
    loads: list[float] = []
    drains: list[float] = []
    for i in range(1, 16):
        intensity = min(1.0, 0.08 * i)
        hvac = gen.tick_metrics(
            asset_id="TRM-C-01",
            asset_type="terminal_hvac",
            zone_id="zone-c",
            behavior=ZoneAirportBehavior.DEGRADING,
            intensity=intensity,
            baselines={
                "power_draw_kw": 130.0,
                "space_temp_c": 25.5,
                "hvac_load_pct": 62.0,
            },
        )
        apron = gen.tick_metrics(
            asset_id="APR-C-01",
            asset_type="apron_drainage",
            zone_id="zone-c",
            behavior=ZoneAirportBehavior.DEGRADING,
            intensity=intensity,
            baselines={"power_draw_kw": 9.0, "drainage_level_pct": 42.0},
        )
        loads.append(hvac["hvac_load_pct"])
        drains.append(apron["drainage_level_pct"])
    assert loads[-1] > loads[0]
    assert drains[-1] >= drains[0]


def test_per_type_metric_subsets_only() -> None:
    gen = AirportTelemetryGenerator(seed=3)
    lighting = gen.tick_metrics(
        asset_id="RWY-A-01",
        asset_type="airfield_lighting",
        zone_id="zone-a",
        behavior=ZoneAirportBehavior.NORMAL,
        intensity=0.0,
        baselines={"power_draw_kw": 25.0},
    )
    assert set(lighting.keys()) == set(ASSET_TYPE_METRICS["airfield_lighting"])
    assert "fuel_level_pct" not in lighting
    assert "pump_online" not in lighting

    fuel = gen.tick_metrics(
        asset_id="FUEL-A-01",
        asset_type="fuel_farm",
        zone_id="zone-a",
        behavior=ZoneAirportBehavior.NORMAL,
        intensity=0.0,
        baselines={"power_draw_kw": 20.0, "fuel_level_pct": 70.0},
    )
    assert set(fuel.keys()) == set(ASSET_TYPE_METRICS["fuel_farm"])
    assert "lighting_ok" not in fuel
    assert "hvac_load_pct" not in fuel


def test_no_nan_or_invalid_values() -> None:
    gen = AirportTelemetryGenerator(seed=1)
    for i in range(30):
        intensity = min(1.0, 0.1 * i)
        vals = gen.tick_metrics(
            asset_id="TRM-D-01",
            asset_type="terminal_hvac",
            zone_id="zone-d",
            behavior=ZoneAirportBehavior.STRONG_DEGRADING,
            intensity=intensity,
            baselines={
                "power_draw_kw": 130.0,
                "space_temp_c": 25.5,
                "hvac_load_pct": 62.0,
            },
        )
        assert set(vals.keys()) == set(ASSET_TYPE_METRICS["terminal_hvac"])
        for _key, value in vals.items():
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not math.isnan(value)


def test_catalog_metrics_exact_eight() -> None:
    assert set(CATALOG_METRICS) == set(AIRPORT_METRICS.keys())


def test_provider_down_tick_still_succeeds_scenario_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=5, mode=AirportScenarioMode.MIXED, weather_enabled=True
        )
        with patch(
            "app.simulator.airport.asset_simulator.WeatherService"
        ) as mock_cls:
            instance = MagicMock()
            instance.get_current.side_effect = WeatherUnavailableError(
                "open-meteo timeout"
            )
            mock_cls.return_value = instance
            count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK
        for zone_id in ("zone-a", "zone-b", "zone-c", "zone-d"):
            bias = sim._weather_bias_by_zone[zone_id]
            assert bias.source == "scenario_only"
            assert bias.drainage_boost == 0.0
            assert bias.lighting_stress == 0.0
            assert bias.power_factor == 1.0
    finally:
        db.close()


def test_open_meteo_success_applies_detectable_bias() -> None:
    """Mocked success applies bias without inventing RVR/ATC products."""
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=5, mode=AirportScenarioMode.NORMAL, weather_enabled=True
        )
        fake = SimpleNamespace(
            wind_speed_kmh=54.0,
            precipitation_mm=6.0,
            weather_code=63,
        )
        with patch(
            "app.simulator.airport.asset_simulator.WeatherService"
        ) as mock_cls:
            instance = MagicMock()
            instance.get_current.return_value = fake
            mock_cls.return_value = instance
            sim.refresh_weather_bias()

        bias = sim._weather_bias_by_zone["zone-a"]
        assert bias.source == "open_meteo"
        assert bias.drainage_boost > 0.0
        assert bias.lighting_stress > 0.0

        gen = AirportTelemetryGenerator(seed=21)
        wet = gen.tick_metrics(
            asset_id="APR-BIAS",
            asset_type="apron_drainage",
            zone_id="zone-a",
            behavior=ZoneAirportBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 8.0, "drainage_level_pct": 35.0},
            weather_bias=bias,
        )
        gen2 = AirportTelemetryGenerator(seed=21)
        plain = gen2.tick_metrics(
            asset_id="APR-BIAS",
            asset_type="apron_drainage",
            zone_id="zone-a",
            behavior=ZoneAirportBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 8.0, "drainage_level_pct": 35.0},
            weather_bias=WeatherBias(source="scenario_only"),
        )
        assert wet["drainage_level_pct"] > plain["drainage_level_pct"]
    finally:
        db.close()


def test_bias_from_current_precip_raises_drainage() -> None:
    clear = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=0.0, weather_code=0)
    )
    wet = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=8.0, weather_code=65)
    )
    assert wet.drainage_boost > clear.drainage_boost
    assert wet.lighting_stress > clear.lighting_stress
    assert wet.source == "open_meteo"


def test_persist_tick_writes_telemetry_and_profile_mirrors() -> None:
    """U3.3 core: persist_tick writes 44 points + profile metric mirrors.

    U3.4 wires rule-based condition into the same persist_tick path — health
    mutation is asserted in ``test_airport_health_u24``.
    """
    seed_all()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=3, mode=AirportScenarioMode.MIXED, weather_enabled=False
        )
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK
        after = db.query(Asset).filter(Asset.utility_kind == "airport").all()
        assert len(after) == 16
        for asset in after:
            assert airport_profile_has_live_metric(asset)
    finally:
        db.close()


def airport_profile_has_live_metric(asset: Asset) -> bool:
    profile = dict(asset.profile or {})
    keys = ASSET_TYPE_METRICS[asset.type]
    return any(k in profile for k in keys)


def test_peer_simulator_modules_still_importable() -> None:
    from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
    from app.simulator.renewables.asset_simulator import RenewablesAssetSimulator
    from app.simulator.road.asset_simulator import RoadAssetSimulator

    assert BuildingsAssetSimulator is not None
    assert RenewablesAssetSimulator is not None
    assert RoadAssetSimulator is not None
