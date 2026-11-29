"""Renewables metric catalog and sensor mapping helpers.

U2.1 foundation — catalog only. Threshold / condition bands belong in
``health.py`` (U2.4). No certified plant-metering ranges here.

POC ASSUMPTION — NOT CERTIFIED PLANT METERING.
"""

from __future__ import annotations

from typing import Any

# Canonical Renewables metric keys (sensors, MQTT, future simulator).
# Frozen U2 DOMAIN_CONTRACT.md §2 — do not add deferred metrics.
RENEWABLES_METRICS: dict[str, dict[str, str]] = {
    "active_power_kw": {"unit": "kW", "label": "Active power"},
    "energy_today_kwh": {"unit": "kWh", "label": "Energy today"},
    "solar_irradiance_wm2": {"unit": "W/m²", "label": "Solar irradiance"},
    "wind_speed_ms": {"unit": "m/s", "label": "Wind speed"},
    "inverter_efficiency_pct": {"unit": "%", "label": "Inverter efficiency"},
    # Discrete state encoded as float (Telemetry.value is float).
    "inverter_online": {"unit": "0-1", "label": "Inverter online"},
}

# Per-type subsets — DOMAIN_CONTRACT.md §2.
ASSET_TYPE_METRICS: dict[str, list[str]] = {
    "solar_array": [
        "active_power_kw",
        "energy_today_kwh",
        "solar_irradiance_wm2",
    ],
    "wind_turbine": [
        "active_power_kw",
        "energy_today_kwh",
        "wind_speed_ms",
    ],
    "inverter_station": [
        "active_power_kw",
        "inverter_efficiency_pct",
        "inverter_online",
    ],
}

# Metric key → Asset.profile field for future live state mirroring.
PROFILE_FIELD_BY_METRIC: dict[str, str] = {
    "active_power_kw": "active_power_kw",
    "energy_today_kwh": "energy_today_kwh",
    "solar_irradiance_wm2": "solar_irradiance_wm2",
    "wind_speed_ms": "wind_speed_ms",
    "inverter_efficiency_pct": "inverter_efficiency_pct",
    "inverter_online": "inverter_online",
}

_DEFAULT_ASSET_METRICS: list[str] = list(RENEWABLES_METRICS.keys())


def metrics_for_asset_type(asset_type: str) -> list[dict[str, Any]]:
    keys = ASSET_TYPE_METRICS.get(asset_type, list(_DEFAULT_ASSET_METRICS))
    return [{"key": k, **RENEWABLES_METRICS[k]} for k in keys if k in RENEWABLES_METRICS]


def catalog() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in RENEWABLES_METRICS.items()]
