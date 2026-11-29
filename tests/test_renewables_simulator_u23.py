"""U2.3 — Renewables simulator temporal telemetry + sticky inverter FSM."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.errors import WeatherUnavailableError
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Telemetry
from app.simulator.renewables.asset_simulator import (
    RenewablesAssetSimulator,
    _bias_from_current,
)
from app.simulator.renewables.scenarios import (
    MIXED_ZONE_BEHAVIOR,
    RenewablesScenarioMode,
    ZoneRenewablesBehavior,
    resolve_zone_behavior,
)
from app.simulator.renewables.telemetry_generator import (
    CATALOG_METRICS,
    FAULT_ENTER_INTENSITY,
    DiscretePathState,
    RenewablesTelemetryGenerator,
    WeatherBias,
)
from app.utilities.renewables.metrics import ASSET_TYPE_METRICS, RENEWABLES_METRICS
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS

# 12 assets × 3 metrics each
EXPECTED_POINTS_PER_TICK = 36


def test_mixed_zone_behavior_mapping() -> None:
    assert (
        resolve_zone_behavior(RenewablesScenarioMode.MIXED, "zone-a")
        == ZoneRenewablesBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(RenewablesScenarioMode.MIXED, "zone-b")
        == ZoneRenewablesBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(RenewablesScenarioMode.MIXED, "zone-c")
        == ZoneRenewablesBehavior.DEGRADING
    )
    assert (
        resolve_zone_behavior(RenewablesScenarioMode.MIXED, "zone-d")
        == ZoneRenewablesBehavior.STRONG_DEGRADING
    )
    assert set(MIXED_ZONE_BEHAVIOR.keys()) == {"zone-a", "zone-b", "zone-c", "zone-d"}


def test_all_twelve_seeded_renewables_assets_simulate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=42, mode=RenewablesScenarioMode.NORMAL, weather_enabled=False
        )
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK

        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()
        assert {a.id for a in assets} == set(RENEWABLES_ASSET_IDS)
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
            assert keys <= set(RENEWABLES_METRICS.keys())
    finally:
        db.close()


def test_only_renewables_metric_keys_generated() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=7, mode=RenewablesScenarioMode.MIXED, weather_enabled=False
        )
        messages = sim.run_once_json()
        keys = {m["payload"]["metric_key"] for m in messages}
        assert keys == set(CATALOG_METRICS)
        assert len(messages) == EXPECTED_POINTS_PER_TICK
        forbidden = {"aqi", "occupancy", "space_temp_c", "baCnet", "link_up"}
        assert keys.isdisjoint(forbidden)
    finally:
        db.close()


def test_normal_zones_keep_inverter_online_on_early_ticks() -> None:
    seed_all()
    db = SessionLocal()
    try:
        for sensor_id in (
            "SNS-INV-A-01-inverter_online",
            "SNS-INV-B-01-inverter_online",
        ):
            db.query(Telemetry).filter(Telemetry.sensor_id == sensor_id).delete(
                synchronize_session=False
            )
        db.commit()

        sim = RenewablesAssetSimulator(
            db, seed=42, mode=RenewablesScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(8):
            sim.persist_tick()

        for sensor_id in (
            "SNS-INV-A-01-inverter_online",
            "SNS-INV-B-01-inverter_online",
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


def test_inverter_online_does_not_randomly_flip_each_tick_in_normal() -> None:
    gen = RenewablesTelemetryGenerator(seed=99)
    ups: list[float] = []
    for _ in range(20):
        vals = gen.tick_metrics(
            asset_id="INV-A-01",
            asset_type="inverter_station",
            zone_id="zone-a",
            behavior=ZoneRenewablesBehavior.NORMAL,
            intensity=0.0,
            baselines={"active_power_kw": 750.0, "inverter_efficiency_pct": 96.0},
        )
        ups.append(vals["inverter_online"])
    assert ups == [1.0] * 20
    assert gen.inverter_state("INV-A-01") == DiscretePathState.OK


def test_inverter_sticky_fault_under_strong_degrading() -> None:
    gen = RenewablesTelemetryGenerator(seed=11)
    saw_fault = False
    for i in range(1, 40):
        intensity = min(1.0, FAULT_ENTER_INTENSITY + 0.01) if i >= 3 else min(1.0, 0.2 * i)
        gen.set_zone_intensity("zone-d", intensity)
        vals = gen.tick_metrics(
            asset_id="INV-D-01",
            asset_type="inverter_station",
            zone_id="zone-d",
            behavior=ZoneRenewablesBehavior.STRONG_DEGRADING,
            intensity=gen.zone_intensity("zone-d"),
            baselines={"active_power_kw": 720.0, "inverter_efficiency_pct": 94.5},
        )
        if vals["inverter_online"] == 0.0:
            saw_fault = True
            break
    assert saw_fault
    assert gen.inverter_state("INV-D-01") in {
        DiscretePathState.FAULT,
        DiscretePathState.RECOVERING,
    }


def test_degrading_mode_drifts_continuous_metrics() -> None:
    gen = RenewablesTelemetryGenerator(seed=11)
    powers: list[float] = []
    effs: list[float] = []
    for i in range(1, 16):
        intensity = min(1.0, 0.08 * i)
        vals = gen.tick_metrics(
            asset_id="INV-C-01",
            asset_type="inverter_station",
            zone_id="zone-c",
            behavior=ZoneRenewablesBehavior.DEGRADING,
            intensity=intensity,
            baselines={"active_power_kw": 720.0, "inverter_efficiency_pct": 94.5},
        )
        powers.append(vals["active_power_kw"])
        effs.append(vals["inverter_efficiency_pct"])
    assert powers[-1] < powers[0]
    assert effs[-1] <= effs[0]


def test_per_type_metric_subsets_only() -> None:
    gen = RenewablesTelemetryGenerator(seed=3)
    solar = gen.tick_metrics(
        asset_id="SOL-A-01",
        asset_type="solar_array",
        zone_id="zone-a",
        behavior=ZoneRenewablesBehavior.NORMAL,
        intensity=0.0,
        baselines={
            "active_power_kw": 250.0,
            "energy_today_kwh": 1200.0,
            "solar_irradiance_wm2": 800.0,
        },
    )
    assert set(solar.keys()) == set(ASSET_TYPE_METRICS["solar_array"])
    assert "wind_speed_ms" not in solar
    assert "inverter_online" not in solar

    wind = gen.tick_metrics(
        asset_id="WT-A-01",
        asset_type="wind_turbine",
        zone_id="zone-a",
        behavior=ZoneRenewablesBehavior.NORMAL,
        intensity=0.0,
        baselines={
            "active_power_kw": 500.0,
            "energy_today_kwh": 2400.0,
            "wind_speed_ms": 8.0,
        },
    )
    assert set(wind.keys()) == set(ASSET_TYPE_METRICS["wind_turbine"])
    assert "solar_irradiance_wm2" not in wind


def test_no_nan_or_invalid_values() -> None:
    gen = RenewablesTelemetryGenerator(seed=1)
    for i in range(30):
        intensity = min(1.0, 0.1 * i)
        vals = gen.tick_metrics(
            asset_id="SOL-D-01",
            asset_type="solar_array",
            zone_id="zone-d",
            behavior=ZoneRenewablesBehavior.STRONG_DEGRADING,
            intensity=intensity,
            baselines={
                "active_power_kw": 230.0,
                "energy_today_kwh": 1050.0,
                "solar_irradiance_wm2": 720.0,
            },
        )
        assert set(vals.keys()) == set(ASSET_TYPE_METRICS["solar_array"])
        for _key, value in vals.items():
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not math.isnan(value)


def test_catalog_metrics_exact_six() -> None:
    assert set(CATALOG_METRICS) == set(RENEWABLES_METRICS.keys())


def test_provider_down_tick_still_succeeds_scenario_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=5, mode=RenewablesScenarioMode.MIXED, weather_enabled=True
        )
        with patch(
            "app.simulator.renewables.asset_simulator.WeatherService"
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
            assert bias.solar_dampen == 1.0
            assert bias.power_factor == 1.0
    finally:
        db.close()


def test_open_meteo_success_applies_detectable_bias() -> None:
    """Mocked success applies bias without claiming certified irradiance."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=5, mode=RenewablesScenarioMode.NORMAL, weather_enabled=True
        )
        fake = SimpleNamespace(
            wind_speed_kmh=54.0,  # 15 m/s
            precipitation_mm=6.0,
            weather_code=63,
        )
        with patch(
            "app.simulator.renewables.asset_simulator.WeatherService"
        ) as mock_cls:
            instance = MagicMock()
            instance.get_current.return_value = fake
            mock_cls.return_value = instance
            sim.refresh_weather_bias()

        bias = sim._weather_bias_by_zone["zone-a"]
        assert bias.source == "open_meteo"
        assert bias.solar_dampen < 1.0
        assert bias.wind_speed_ms_target is not None
        assert abs(bias.wind_speed_ms_target - 15.0) < 0.01

        # Detectable irradiance dampening vs scenario-only baseline walk.
        gen = RenewablesTelemetryGenerator(seed=21)
        dampened = gen.tick_metrics(
            asset_id="SOL-BIAS",
            asset_type="solar_array",
            zone_id="zone-a",
            behavior=ZoneRenewablesBehavior.NORMAL,
            intensity=0.0,
            baselines={
                "active_power_kw": 250.0,
                "energy_today_kwh": 1200.0,
                "solar_irradiance_wm2": 800.0,
            },
            weather_bias=bias,
        )
        gen2 = RenewablesTelemetryGenerator(seed=21)
        plain = gen2.tick_metrics(
            asset_id="SOL-BIAS",
            asset_type="solar_array",
            zone_id="zone-a",
            behavior=ZoneRenewablesBehavior.NORMAL,
            intensity=0.0,
            baselines={
                "active_power_kw": 250.0,
                "energy_today_kwh": 1200.0,
                "solar_irradiance_wm2": 800.0,
            },
            weather_bias=WeatherBias(source="scenario_only"),
        )
        assert dampened["solar_irradiance_wm2"] < plain["solar_irradiance_wm2"]
    finally:
        db.close()


def test_bias_from_current_precip_dampen_poc_assumption() -> None:
    clear = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=0.0, weather_code=0)
    )
    wet = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=8.0, weather_code=65)
    )
    assert clear.solar_dampen > wet.solar_dampen
    assert wet.source == "open_meteo"


def test_persist_batch_evaluates_condition() -> None:
    """U2.4+: persist_tick batch-evaluates condition (alerts covered in U2.5)."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=3, mode=RenewablesScenarioMode.MIXED, weather_enabled=False
        )
        sim.persist_tick()
        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()
        assert all(
            dict(a.profile or {}).get("assessment_kind")
            == "rule_based_condition_assessment"
            for a in assets
        )
        assert all(
            dict(a.profile or {}).get("condition")
            in {"healthy", "warning", "high_risk", "critical", "unavailable"}
            for a in assets
        )
    finally:
        db.close()


def test_peer_simulator_modules_still_importable() -> None:
    from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
    from app.simulator.communications.asset_simulator import CommunicationsAssetSimulator
    from app.simulator.gas.asset_simulator import GasAssetSimulator
    from app.simulator.road.asset_simulator import RoadAssetSimulator

    assert BuildingsAssetSimulator is not None
    assert CommunicationsAssetSimulator is not None
    assert GasAssetSimulator is not None
    assert RoadAssetSimulator is not None
