"""U3.2 — Airport asset/sensor seed foundation."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Utility, Zone
from app.utilities.airport.metrics import AIRPORT_METRICS, ASSET_TYPE_METRICS
from app.utilities.airport.seed_catalog import (
    AIRPORT_ASSET_IDS,
    AIRPORT_ASSETS,
    AIRPORT_UTILITY,
)
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS, BUILDINGS_ASSETS
from app.utilities.communications.seed_catalog import (
    COMMUNICATIONS_ASSET_IDS,
    COMMUNICATIONS_ASSETS,
)
from app.utilities.gas.seed_catalog import GAS_ASSET_IDS, GAS_ASSETS
from app.utilities.power.seed_catalog import POWER_ASSET_IDS, POWER_ASSETS
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS, RENEWABLES_ASSETS
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS, ROAD_ASSETS
from app.utilities.water.seed_catalog import WATER_ASSETS, ZONES

EXPECTED_AIRPORT_TYPES = {
    "airfield_lighting",
    "fuel_farm",
    "terminal_hvac",
    "apron_drainage",
}
EXPECTED_ZONES = {"zone-a", "zone-b", "zone-c", "zone-d"}
EXPECTED_TYPE_SUBSETS = {
    "airfield_lighting": {
        "power_draw_kw",
        "lighting_ok",
    },
    "fuel_farm": {
        "power_draw_kw",
        "fuel_level_pct",
        "fuel_system_ok",
    },
    "terminal_hvac": {
        "power_draw_kw",
        "space_temp_c",
        "hvac_load_pct",
    },
    "apron_drainage": {
        "power_draw_kw",
        "drainage_level_pct",
        "pump_online",
    },
}
# (2 + 3 + 3 + 3) × 4 zones = 44
EXPECTED_AIRPORT_SENSOR_COUNT = 44


def test_airport_seed_catalog_imports_and_shape() -> None:
    assert AIRPORT_UTILITY["kind"] == "airport"
    assert AIRPORT_UTILITY["id"] == "util-airport-01"
    assert len(AIRPORT_ASSETS) == 16
    assert {a["id"] for a in AIRPORT_ASSETS} == set(AIRPORT_ASSET_IDS)
    assert len(AIRPORT_ASSET_IDS) == len(set(AIRPORT_ASSET_IDS))
    assert all(a["utility_kind"] == "airport" for a in AIRPORT_ASSETS)
    assert {a["zone_id"] for a in AIRPORT_ASSETS} == EXPECTED_ZONES
    assert {a["type"] for a in AIRPORT_ASSETS} == EXPECTED_AIRPORT_TYPES

    for zone_id in EXPECTED_ZONES:
        in_zone = [a for a in AIRPORT_ASSETS if a["zone_id"] == zone_id]
        assert len(in_zone) == 4
        assert {a["type"] for a in in_zone} == EXPECTED_AIRPORT_TYPES

    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected

    # IDs must not collide with Water…Renewables.
    assert set(AIRPORT_ASSET_IDS).isdisjoint({a["id"] for a in WATER_ASSETS})
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(POWER_ASSET_IDS))
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(GAS_ASSET_IDS))
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(COMMUNICATIONS_ASSET_IDS))
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(ROAD_ASSET_IDS))
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(BUILDINGS_ASSET_IDS))
    assert set(AIRPORT_ASSET_IDS).isdisjoint(set(RENEWABLES_ASSET_IDS))

    catalog_zone_ids = {z["id"] for z in ZONES}
    assert EXPECTED_ZONES <= catalog_zone_ids
    for asset in AIRPORT_ASSETS:
        assert asset["zone_id"] in catalog_zone_ids
        assert isinstance(asset["latitude"], float)
        assert isinstance(asset["longitude"], float)
        assert asset["status"] == "operational"
        assert asset["health"] == 100.0
        profile = asset["profile"]
        if asset["type"] == "airfield_lighting":
            assert asset["weather_exposure"] == "high"
            assert profile.get("lighting_ok") == 1.0
            assert "nominal_power_draw_kw" in profile
        elif asset["type"] == "fuel_farm":
            assert asset["weather_exposure"] == "low"
            assert profile.get("fuel_system_ok") == 1.0
            assert "nominal_fuel_level_pct" in profile
        elif asset["type"] == "terminal_hvac":
            assert asset["weather_exposure"] == "high"
            assert "nominal_hvac_load_pct" in profile
            assert "nominal_space_temp_c" in profile
        elif asset["type"] == "apron_drainage":
            assert asset["weather_exposure"] == "high"
            assert profile.get("pump_online") == 1.0
            assert "nominal_drainage_level_pct" in profile


def test_airport_seed_persists_assets_and_sensors() -> None:
    seed_all()
    db = SessionLocal()
    try:
        util = db.get(Utility, AIRPORT_UTILITY["id"])
        assert util is not None
        assert util.kind == "airport"
        assert util.enabled is True

        assets = db.query(Asset).filter(Asset.utility_kind == "airport").all()
        assert len(assets) == 16
        assert {a.id for a in assets} == set(AIRPORT_ASSET_IDS)
        assert {a.type for a in assets} == EXPECTED_AIRPORT_TYPES
        assert {a.zone_id for a in assets} == EXPECTED_ZONES
        assert all(a.utility_kind == "airport" for a in assets)

        for zone_id in EXPECTED_ZONES:
            in_zone = [a for a in assets if a.zone_id == zone_id]
            assert len(in_zone) == 4
            assert {a.type for a in in_zone} == EXPECTED_AIRPORT_TYPES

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
                assert sensor.unit == AIRPORT_METRICS[sensor.metric_key]["unit"]
                sensor_ids.append(sensor.id)

        assert sensor_total == EXPECTED_AIRPORT_SENSOR_COUNT
        assert len(sensor_ids) == len(set(sensor_ids))

        for zone_id in EXPECTED_ZONES:
            zone = db.get(Zone, zone_id)
            assert zone is not None
            assert "airport" in (zone.utility_kinds or [])
    finally:
        db.close()


def test_airport_seed_idempotent_and_other_utilities_intact() -> None:
    first = seed_all()
    second = seed_all()
    assert first["utilities"] == 9
    assert second["utilities"] == 9
    from app.utilities.rail.seed_catalog import RAIL_ASSETS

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
        assert db.query(Asset).filter(Asset.utility_kind == "airport").count() == 16
        assert {
            a.id for a in db.query(Asset).filter(Asset.utility_kind == "airport")
        } == set(AIRPORT_ASSET_IDS)
        airport_sensors = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "airport")
            .count()
        )
        assert airport_sensors == EXPECTED_AIRPORT_SENSOR_COUNT
    finally:
        db.close()
