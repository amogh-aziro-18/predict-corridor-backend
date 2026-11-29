"""U2.2 — Renewables asset/sensor seed foundation."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Utility, Zone
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS, BUILDINGS_ASSETS
from app.utilities.communications.seed_catalog import (
    COMMUNICATIONS_ASSET_IDS,
    COMMUNICATIONS_ASSETS,
)
from app.utilities.gas.seed_catalog import GAS_ASSET_IDS, GAS_ASSETS
from app.utilities.power.seed_catalog import POWER_ASSET_IDS, POWER_ASSETS
from app.utilities.renewables.metrics import ASSET_TYPE_METRICS, RENEWABLES_METRICS
from app.utilities.renewables.seed_catalog import (
    RENEWABLES_ASSET_IDS,
    RENEWABLES_ASSETS,
    RENEWABLES_UTILITY,
)
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS, ROAD_ASSETS
from app.utilities.water.seed_catalog import WATER_ASSETS, ZONES

EXPECTED_RENEWABLES_TYPES = {
    "solar_array",
    "wind_turbine",
    "inverter_station",
}
EXPECTED_ZONES = {"zone-a", "zone-b", "zone-c", "zone-d"}
EXPECTED_TYPE_SUBSETS = {
    "solar_array": {
        "active_power_kw",
        "energy_today_kwh",
        "solar_irradiance_wm2",
    },
    "wind_turbine": {
        "active_power_kw",
        "energy_today_kwh",
        "wind_speed_ms",
    },
    "inverter_station": {
        "active_power_kw",
        "inverter_efficiency_pct",
        "inverter_online",
    },
}
# 3 metrics × 12 assets = 36
EXPECTED_RENEWABLES_SENSOR_COUNT = 3 * 12


def test_renewables_seed_catalog_imports_and_shape() -> None:
    assert RENEWABLES_UTILITY["kind"] == "renewables"
    assert RENEWABLES_UTILITY["id"] == "util-renewables-01"
    assert len(RENEWABLES_ASSETS) == 12
    assert {a["id"] for a in RENEWABLES_ASSETS} == set(RENEWABLES_ASSET_IDS)
    assert len(RENEWABLES_ASSET_IDS) == len(set(RENEWABLES_ASSET_IDS))
    assert all(a["utility_kind"] == "renewables" for a in RENEWABLES_ASSETS)
    assert {a["zone_id"] for a in RENEWABLES_ASSETS} == EXPECTED_ZONES
    assert {a["type"] for a in RENEWABLES_ASSETS} == EXPECTED_RENEWABLES_TYPES

    for zone_id in EXPECTED_ZONES:
        in_zone = [a for a in RENEWABLES_ASSETS if a["zone_id"] == zone_id]
        assert len(in_zone) == 3
        assert {a["type"] for a in in_zone} == EXPECTED_RENEWABLES_TYPES

    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected

    # IDs must not collide with Water…Buildings.
    assert set(RENEWABLES_ASSET_IDS).isdisjoint({a["id"] for a in WATER_ASSETS})
    assert set(RENEWABLES_ASSET_IDS).isdisjoint(set(POWER_ASSET_IDS))
    assert set(RENEWABLES_ASSET_IDS).isdisjoint(set(GAS_ASSET_IDS))
    assert set(RENEWABLES_ASSET_IDS).isdisjoint(set(COMMUNICATIONS_ASSET_IDS))
    assert set(RENEWABLES_ASSET_IDS).isdisjoint(set(ROAD_ASSET_IDS))
    assert set(RENEWABLES_ASSET_IDS).isdisjoint(set(BUILDINGS_ASSET_IDS))

    catalog_zone_ids = {z["id"] for z in ZONES}
    assert EXPECTED_ZONES <= catalog_zone_ids
    for asset in RENEWABLES_ASSETS:
        assert asset["zone_id"] in catalog_zone_ids
        assert isinstance(asset["latitude"], float)
        assert isinstance(asset["longitude"], float)
        assert asset["status"] == "operational"
        assert asset["health"] == 100.0
        if asset["type"] in {"solar_array", "wind_turbine"}:
            assert asset["weather_exposure"] == "high"
        elif asset["type"] == "inverter_station":
            assert asset["weather_exposure"] == "low"


def test_renewables_seed_persists_assets_and_sensors() -> None:
    seed_all()
    db = SessionLocal()
    try:
        util = db.get(Utility, RENEWABLES_UTILITY["id"])
        assert util is not None
        assert util.kind == "renewables"
        assert util.enabled is True

        assets = db.query(Asset).filter(Asset.utility_kind == "renewables").all()
        assert len(assets) == 12
        assert {a.id for a in assets} == set(RENEWABLES_ASSET_IDS)
        assert {a.type for a in assets} == EXPECTED_RENEWABLES_TYPES
        assert {a.zone_id for a in assets} == EXPECTED_ZONES
        assert all(a.utility_kind == "renewables" for a in assets)

        for zone_id in EXPECTED_ZONES:
            in_zone = [a for a in assets if a.zone_id == zone_id]
            assert len(in_zone) == 3
            assert {a.type for a in in_zone} == EXPECTED_RENEWABLES_TYPES

        sensor_ids: list[str] = []
        sensor_total = 0
        for asset in assets:
            expected = set(ASSET_TYPE_METRICS[asset.type])
            assert expected == EXPECTED_TYPE_SUBSETS[asset.type]
            sensors = db.query(Sensor).filter(Sensor.asset_id == asset.id).all()
            keys = {s.metric_key for s in sensors}
            assert keys == expected
            sensor_total += len(sensors)
            for sensor in sensors:
                assert sensor.id == f"SNS-{asset.id}-{sensor.metric_key}"
                assert sensor.unit == RENEWABLES_METRICS[sensor.metric_key]["unit"]
                sensor_ids.append(sensor.id)

        assert sensor_total == EXPECTED_RENEWABLES_SENSOR_COUNT
        assert len(sensor_ids) == len(set(sensor_ids))

        for zone_id in EXPECTED_ZONES:
            zone = db.get(Zone, zone_id)
            assert zone is not None
            assert "renewables" in (zone.utility_kinds or [])
    finally:
        db.close()


def test_renewables_seed_idempotent_and_other_utilities_intact() -> None:
    first = seed_all()
    second = seed_all()
    from app.utilities.airport.seed_catalog import AIRPORT_ASSETS
    from app.utilities.rail.seed_catalog import RAIL_ASSETS

    assert first["utilities"] == 9
    assert second["utilities"] == 9
    expected_assets = (
        len(WATER_ASSETS)
        + len(POWER_ASSETS)
        + len(GAS_ASSETS)
        + len(COMMUNICATIONS_ASSETS)
        + len(ROAD_ASSETS)
        + len(BUILDINGS_ASSETS)
        + len(RENEWABLES_ASSETS)
        + len(AIRPORT_ASSETS)
        + len(RAIL_ASSETS)
    )
    assert first["assets"] == expected_assets
    assert second["assets"] == first["assets"]
    assert first["sensors"] == second["sensors"]

    db = SessionLocal()
    try:
        assert db.query(Asset).filter(Asset.utility_kind == "water").count() == len(
            WATER_ASSETS
        )
        assert db.query(Asset).filter(Asset.utility_kind == "power").count() == len(
            POWER_ASSETS
        )
        assert db.query(Asset).filter(Asset.utility_kind == "gas").count() == len(GAS_ASSETS)
        assert (
            db.query(Asset).filter(Asset.utility_kind == "communications").count() == 8
        )
        assert db.query(Asset).filter(Asset.utility_kind == "road").count() == 8
        assert db.query(Asset).filter(Asset.utility_kind == "buildings").count() == 16
        assert db.query(Asset).filter(Asset.utility_kind == "renewables").count() == 12
        assert {
            a.id for a in db.query(Asset).filter(Asset.utility_kind == "renewables")
        } == set(RENEWABLES_ASSET_IDS)
        renewables_sensors = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "renewables")
            .count()
        )
        assert renewables_sensors == EXPECTED_RENEWABLES_SENSOR_COUNT
    finally:
        db.close()
