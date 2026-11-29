"""Rail metric catalog and sensor mapping helpers.

U4.1 foundation — catalog only. Threshold / condition bands belong in
``health.py`` (U4.4). No certified railway metering ranges here.

POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.
"""

from __future__ import annotations

from typing import Any

# Canonical Rail metric keys (sensors, MQTT, future simulator).
# Frozen U4 DOMAIN_CONTRACT.md §2 — do not add deferred metrics.
RAIL_METRICS: dict[str, dict[str, str]] = {
    "power_draw_kw": {"unit": "kW", "label": "Power draw"},
    # Discrete state encoded as float (Telemetry.value is float).
    "signal_ok": {"unit": "0-1", "label": "Signal OK"},
    "interlocking_ok": {"unit": "0-1", "label": "Interlocking OK"},
    "traction_load_pct": {"unit": "%", "label": "Traction load"},
    "voltage_kv": {"unit": "kV", "label": "Voltage"},
    "substation_online": {"unit": "0-1", "label": "Substation online"},
    "siding_occupancy_pct": {"unit": "%", "label": "Siding occupancy"},
}

# Per-type subsets — DOMAIN_CONTRACT.md §2.
ASSET_TYPE_METRICS: dict[str, list[str]] = {
    "signalling_cabin": [
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
    ],
    "traction_substation": [
        "power_draw_kw",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
    ],
    "freight_siding": [
        "power_draw_kw",
        "siding_occupancy_pct",
    ],
}

# Metric key → Asset.profile field for future live state mirroring.
PROFILE_FIELD_BY_METRIC: dict[str, str] = {
    "power_draw_kw": "power_draw_kw",
    "signal_ok": "signal_ok",
    "interlocking_ok": "interlocking_ok",
    "traction_load_pct": "traction_load_pct",
    "voltage_kv": "voltage_kv",
    "substation_online": "substation_online",
    "siding_occupancy_pct": "siding_occupancy_pct",
}

_DEFAULT_ASSET_METRICS: list[str] = list(RAIL_METRICS.keys())


def metrics_for_asset_type(asset_type: str) -> list[dict[str, Any]]:
    keys = ASSET_TYPE_METRICS.get(asset_type, list(_DEFAULT_ASSET_METRICS))
    return [{"key": k, **RAIL_METRICS[k]} for k in keys if k in RAIL_METRICS]


def catalog() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in RAIL_METRICS.items()]
