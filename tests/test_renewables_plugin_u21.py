"""U2.1 — Renewables plugin registration + metric catalog foundation."""

from __future__ import annotations

from app.domain.enums import UtilityKind
from app.utilities.buildings.plugin import BuildingsPlugin
from app.utilities.communications.plugin import CommunicationsPlugin
from app.utilities.gas.plugin import GasPlugin
from app.utilities.power.plugin import PowerPlugin
from app.utilities.registry import bootstrap_plugins, registry
from app.utilities.renewables.metrics import (
    ASSET_TYPE_METRICS,
    PROFILE_FIELD_BY_METRIC,
    RENEWABLES_METRICS,
    catalog,
)
from app.utilities.renewables.plugin import RenewablesPlugin
from app.utilities.road.plugin import RoadPlugin
from app.utilities.water.plugin import WaterPlugin

EXPECTED_RENEWABLES_TYPES = {
    "solar_array",
    "wind_turbine",
    "inverter_station",
}
EXPECTED_RENEWABLES_METRICS = {
    "active_power_kw",
    "energy_today_kwh",
    "solar_irradiance_wm2",
    "wind_speed_ms",
    "inverter_efficiency_pct",
    "inverter_online",
}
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


def test_renewables_plugin_imports_and_kind() -> None:
    plugin = RenewablesPlugin()
    assert plugin.kind == UtilityKind.RENEWABLES.value
    assert plugin.kind == "renewables"
    assert plugin.display_name == "Renewables"
    assert set(plugin.asset_types()) == EXPECTED_RENEWABLES_TYPES


def test_renewables_metric_catalog_exact_six() -> None:
    rows = catalog()
    keys = [row["key"] for row in rows]
    assert len(keys) == 6
    assert len(set(keys)) == 6
    assert set(keys) == EXPECTED_RENEWABLES_METRICS
    assert set(RENEWABLES_METRICS.keys()) == EXPECTED_RENEWABLES_METRICS

    by_key = {row["key"]: row for row in rows}
    assert by_key["active_power_kw"]["unit"] == "kW"
    assert by_key["energy_today_kwh"]["unit"] == "kWh"
    assert by_key["solar_irradiance_wm2"]["unit"] == "W/m²"
    assert by_key["wind_speed_ms"]["unit"] == "m/s"
    assert by_key["inverter_efficiency_pct"]["unit"] == "%"
    assert by_key["inverter_online"]["unit"] == "0-1"

    assert set(ASSET_TYPE_METRICS.keys()) == EXPECTED_RENEWABLES_TYPES
    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected, asset_type
    assert set(PROFILE_FIELD_BY_METRIC.keys()) == EXPECTED_RENEWABLES_METRICS


def test_bootstrap_registers_renewables() -> None:
    bootstrap_plugins(
        [
            "water",
            "power",
            "gas",
            "communications",
            "road",
            "buildings",
            "renewables",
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
    }
    plugin = registry.get("renewables")
    assert isinstance(plugin, RenewablesPlugin)
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_RENEWABLES_METRICS


def test_existing_peer_plugins_still_import() -> None:
    assert WaterPlugin().kind == UtilityKind.WATER.value
    assert PowerPlugin().kind == UtilityKind.POWER.value
    assert GasPlugin().kind == UtilityKind.GAS.value
    assert CommunicationsPlugin().kind == UtilityKind.COMMUNICATIONS.value
    assert RoadPlugin().kind == UtilityKind.ROAD.value
    assert BuildingsPlugin().kind == UtilityKind.BUILDINGS.value
    assert set(WaterPlugin().asset_types())
    assert set(PowerPlugin().asset_types())
    assert set(GasPlugin().asset_types())
    assert set(CommunicationsPlugin().asset_types())
    assert set(RoadPlugin().asset_types())
    assert set(BuildingsPlugin().asset_types())
