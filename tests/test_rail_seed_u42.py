"""U4.2 — Rail asset/sensor seed foundation."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Utility, Zone
from app.utilities.airport.seed_catalog import AIRPORT_ASSET_IDS
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS, BUILDINGS_ASSETS
from app.utilities.communications.seed_catalog import (
    COMMUNICATIONS_ASSET_IDS,
    COMMUNICATIONS_ASSETS,
)
from app.utilities.gas.seed_catalog import GAS_ASSET_IDS, GAS_ASSETS
from app.utilities.power.seed_catalog import POWER_ASSET_IDS, POWER_ASSETS
from app.utilities.rail.metrics import ASSET_TYPE_METRICS, RAIL_METRICS
from app.utilities.rail.seed_catalog import (
    RAIL_ASSET_IDS,
    RAIL_ASSETS,
    RAIL_UTILITY,
)
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS, RENEWABLES_ASSETS
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS, ROAD_ASSETS
from app.utilities.water.seed_catalog import WATER_ASSETS, ZONES

EXPECTED_RAIL_TYPES = {
    "signalling_cabin",
    "traction_substation",
    "freight_siding",
}
EXPECTED_ZONES = {"zone-a", "zone-b", "zone-c", "zone-d"}
EXPECTED_TYPE_SUBSETS = {
    "signalling_cabin": {
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
    },
    "traction_substation": {
        "power_draw_kw",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
    },
    "freight_siding": {
        "power_draw_kw",
        "siding_occupancy_pct",
    },
}
# (3 + 4 + 2) × 4 zones = 36
EXPECTED_RAIL_SENSOR_COUNT = 36


def test_rail_seed_catalog_imports_and_shape() -> None:
    assert RAIL_UTILITY["kind"] == "rail"
    assert RAIL_UTILITY["id"] == "util-rail-01"
    assert len(RAIL_ASSETS) == 12
    assert {a["id"] for a in RAIL_ASSETS} == set(RAIL_ASSET_IDS)
    assert len(RAIL_ASSET_IDS) == len(set(RAIL_ASSET_IDS))
    assert all(a["utility_kind"] == "rail" for a in RAIL_ASSETS)
    assert {a["zone_id"] for a in RAIL_ASSETS} == EXPECTED_ZONES
    assert {a["type"] for a in RAIL_ASSETS} == EXPECTED_RAIL_TYPES

    for zone_id in EXPECTED_ZONES:
        in_zone = [a for a in RAIL_ASSETS if a["zone_id"] == zone_id]
        assert len(in_zone) == 3
        assert {a["type"] for a in in_zone} == EXPECTED_RAIL_TYPES

    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected

    # IDs must not collide with Water…Airport.
    assert set(RAIL_ASSET_IDS).isdisjoint({a["id"] for a in WATER_ASSETS})
    assert set(RAIL_ASSET_IDS).isdisjoint(set(POWER_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(GAS_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(COMMUNICATIONS_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(ROAD_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(BUILDINGS_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(RENEWABLES_ASSET_IDS))
    assert set(RAIL_ASSET_IDS).isdisjoint(set(AIRPORT_ASSET_IDS))

    catalog_zone_ids = {z["id"] for z in ZONES}
    assert EXPECTED_ZONES <= catalog_zone_ids
    for asset in RAIL_ASSETS:
        assert asset["zone_id"] in catalog_zone_ids
        assert isinstance(asset["latitude"], float)
        assert isinstance(asset["longitude"], float)
        assert asset["status"] == "operational"
        assert asset["health"] == 100.0
        profile = asset["profile"]
        if asset["type"] == "signalling_cabin":
            assert asset["weather_exposure"] == "high"
            assert profile.get("signal_ok") == 1.0
            assert profile.get("interlocking_ok") == 1.0
            assert "nominal_power_draw_kw" in profile
        elif asset["type"] == "traction_substation":
            assert asset["weather_exposure"] == "low"
            assert profile.get("substation_online") == 1.0
            assert "nominal_traction_load_pct" in profile
            assert "nominal_voltage_kv" in profile
            assert "nominal_power_draw_kw" in profile
        elif asset["type"] == "freight_siding":
            assert asset["weather_exposure"] == "high"
            assert "nominal_siding_occupancy_pct" in profile
            assert "nominal_power_draw_kw" in profile


def test_rail_seed_persists_assets_and_sensors() -> None:
    seed_all()
    db = SessionLocal()
    try:
        util = db.get(Utility, RAIL_UTILITY["id"])
        assert util is not None
        assert util.kind == "rail"
        assert util.enabled is True

        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        assert len(assets) == 12
        assert {a.id for a in assets} == set(RAIL_ASSET_IDS)
        assert {a.type for a in assets} == EXPECTED_RAIL_TYPES
        assert {a.zone_id for a in assets} == EXPECTED_ZONES
        assert all(a.utility_kind == "rail" for a in assets)

        for zone_id in EXPECTED_ZONES:
            in_zone = [a for a in assets if a.zone_id == zone_id]
            assert len(in_zone) == 3
            assert {a.type for a in in_zone} == EXPECTED_RAIL_TYPES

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
                assert sensor.unit == RAIL_METRICS[sensor.metric_key]["unit"]
                sensor_ids.append(sensor.id)

        assert sensor_total == EXPECTED_RAIL_SENSOR_COUNT
        assert len(sensor_ids) == len(set(sensor_ids))

        for zone_id in EXPECTED_ZONES:
            zone = db.get(Zone, zone_id)
            assert zone is not None
            assert "rail" in (zone.utility_kinds or [])
    finally:
        db.close()


def test_rail_seed_idempotent_and_other_utilities_intact() -> None:
    first = seed_all()
    second = seed_all()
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
        + 16  # Airport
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
            POWER_ASSET_IDS
        )
        assert db.query(Asset).filter(Asset.utility_kind == "gas").count() == len(GAS_ASSETS)
        assert (
            db.query(Asset).filter(Asset.utility_kind == "communications").count() == 8
        )
        assert db.query(Asset).filter(Asset.utility_kind == "road").count() == 8
        assert db.query(Asset).filter(Asset.utility_kind == "buildings").count() == 16
        assert db.query(Asset).filter(Asset.utility_kind == "renewables").count() == 12
        assert db.query(Asset).filter(Asset.utility_kind == "airport").count() == 16
        assert db.query(Asset).filter(Asset.utility_kind == "rail").count() == 12
        assert {
            a.id for a in db.query(Asset).filter(Asset.utility_kind == "rail")
        } == set(RAIL_ASSET_IDS)
        rail_sensors = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "rail")
            .count()
        )
        assert rail_sensors == EXPECTED_RAIL_SENSOR_COUNT
    finally:
        db.close()
