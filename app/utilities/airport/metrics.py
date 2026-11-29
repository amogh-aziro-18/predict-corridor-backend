"""Airport metric catalog and sensor mapping helpers.

U3.1 foundation — catalog only. Threshold / condition bands belong in
``health.py`` (U3.4). No certified airside metering ranges here.

POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.
"""

from __future__ import annotations

from typing import Any

# Canonical Airport metric keys (sensors, MQTT, future simulator).
# Frozen U3 DOMAIN_CONTRACT.md §2 — do not add deferred metrics.
AIRPORT_METRICS: dict[str, dict[str, str]] = {
    "power_draw_kw": {"unit": "kW", "label": "Power draw"},
    # Discrete state encoded as float (Telemetry.value is float).
    "lighting_ok": {"unit": "0-1", "label": "Lighting OK"},
    "fuel_level_pct": {"unit": "%", "label": "Fuel level"},
    "fuel_system_ok": {"unit": "0-1", "label": "Fuel system OK"},
    "space_temp_c": {"unit": "°C", "label": "Space temperature"},
    "hvac_load_pct": {"unit": "%", "label": "HVAC load"},
    "drainage_level_pct": {"unit": "%", "label": "Drainage level"},
    "pump_online": {"unit": "0-1", "label": "Pump online"},
}

# Per-type subsets — DOMAIN_CONTRACT.md §2.
ASSET_TYPE_METRICS: dict[str, list[str]] = {
    "airfield_lighting": [
        "power_draw_kw",
        "lighting_ok",
    ],
    "fuel_farm": [
        "power_draw_kw",
        "fuel_level_pct",
        "fuel_system_ok",
    ],
    "terminal_hvac": [
        "power_draw_kw",
        "space_temp_c",
        "hvac_load_pct",
    ],
    "apron_drainage": [
        "power_draw_kw",
        "drainage_level_pct",
        "pump_online",
    ],
}

# Metric key → Asset.profile field for future live state mirroring.
PROFILE_FIELD_BY_METRIC: dict[str, str] = {
    "power_draw_kw": "power_draw_kw",
    "lighting_ok": "lighting_ok",
    "fuel_level_pct": "fuel_level_pct",
    "fuel_system_ok": "fuel_system_ok",
    "space_temp_c": "space_temp_c",
    "hvac_load_pct": "hvac_load_pct",
    "drainage_level_pct": "drainage_level_pct",
    "pump_online": "pump_online",
}

_DEFAULT_ASSET_METRICS: list[str] = list(AIRPORT_METRICS.keys())


def metrics_for_asset_type(asset_type: str) -> list[dict[str, Any]]:
    keys = ASSET_TYPE_METRICS.get(asset_type, list(_DEFAULT_ASSET_METRICS))
    return [{"key": k, **AIRPORT_METRICS[k]} for k in keys if k in AIRPORT_METRICS]


def catalog() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in AIRPORT_METRICS.items()]
