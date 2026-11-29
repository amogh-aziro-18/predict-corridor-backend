"""U3.1 — Airport plugin registration + metric catalog foundation."""

from __future__ import annotations

from app.domain.enums import UtilityKind
from app.utilities.airport.metrics import (
    AIRPORT_METRICS,
    ASSET_TYPE_METRICS,
    PROFILE_FIELD_BY_METRIC,
    catalog,
)
from app.utilities.airport.plugin import AirportPlugin
from app.utilities.buildings.plugin import BuildingsPlugin
from app.utilities.communications.plugin import CommunicationsPlugin
from app.utilities.gas.plugin import GasPlugin
from app.utilities.power.plugin import PowerPlugin
from app.utilities.registry import bootstrap_plugins, registry
from app.utilities.renewables.plugin import RenewablesPlugin
from app.utilities.road.plugin import RoadPlugin
from app.utilities.water.plugin import WaterPlugin

EXPECTED_AIRPORT_TYPES = {
    "airfield_lighting",
    "fuel_farm",
    "terminal_hvac",
    "apron_drainage",
}
EXPECTED_AIRPORT_METRICS = {
    "power_draw_kw",
    "lighting_ok",
    "fuel_level_pct",
    "fuel_system_ok",
    "space_temp_c",
    "hvac_load_pct",
    "drainage_level_pct",
    "pump_online",
}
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


def test_airport_plugin_imports_and_kind() -> None:
    plugin = AirportPlugin()
    assert plugin.kind == UtilityKind.AIRPORT.value
    assert plugin.kind == "airport"
    assert plugin.display_name == "Airport"
    assert set(plugin.asset_types()) == EXPECTED_AIRPORT_TYPES


def test_airport_metric_catalog_exact_eight() -> None:
    rows = catalog()
    keys = [row["key"] for row in rows]
    assert len(keys) == 8
    assert len(set(keys)) == 8
    assert set(keys) == EXPECTED_AIRPORT_METRICS
    assert set(AIRPORT_METRICS.keys()) == EXPECTED_AIRPORT_METRICS

    by_key = {row["key"]: row for row in rows}
    assert by_key["power_draw_kw"]["unit"] == "kW"
    assert by_key["lighting_ok"]["unit"] == "0-1"
    assert by_key["fuel_level_pct"]["unit"] == "%"
    assert by_key["fuel_system_ok"]["unit"] == "0-1"
    assert by_key["space_temp_c"]["unit"] == "°C"
    assert by_key["hvac_load_pct"]["unit"] == "%"
    assert by_key["drainage_level_pct"]["unit"] == "%"
    assert by_key["pump_online"]["unit"] == "0-1"

    assert set(ASSET_TYPE_METRICS.keys()) == EXPECTED_AIRPORT_TYPES
    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected, asset_type
    assert set(PROFILE_FIELD_BY_METRIC.keys()) == EXPECTED_AIRPORT_METRICS


def test_bootstrap_registers_airport() -> None:
    bootstrap_plugins(
        [
            "water",
            "power",
            "gas",
            "communications",
            "road",
            "buildings",
            "renewables",
            "airport",
        ]
    )
    assert set(registry.kinds()) >= {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
    }
    plugin = registry.get("airport")
    assert isinstance(plugin, AirportPlugin)
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_AIRPORT_METRICS


def test_existing_peer_plugins_still_import() -> None:
    assert WaterPlugin().kind == UtilityKind.WATER.value
    assert PowerPlugin().kind == UtilityKind.POWER.value
    assert GasPlugin().kind == UtilityKind.GAS.value
    assert CommunicationsPlugin().kind == UtilityKind.COMMUNICATIONS.value
    assert RoadPlugin().kind == UtilityKind.ROAD.value
    assert BuildingsPlugin().kind == UtilityKind.BUILDINGS.value
    assert RenewablesPlugin().kind == UtilityKind.RENEWABLES.value
    assert set(WaterPlugin().asset_types())
    assert set(PowerPlugin().asset_types())
    assert set(GasPlugin().asset_types())
    assert set(CommunicationsPlugin().asset_types())
    assert set(RoadPlugin().asset_types())
    assert set(BuildingsPlugin().asset_types())
    assert set(RenewablesPlugin().asset_types())
