"""Buildings metric catalog and sensor mapping helpers.

U1.1 foundation — catalog only. Threshold / condition bands belong in
``health.py`` (U1.4). No engineering-certified ranges here.
"""

from __future__ import annotations

from typing import Any

# Canonical Buildings metric keys (sensors, MQTT, future simulator).
# Frozen U1 DOMAIN_CONTRACT.md — do not add deferred metrics.
BUILDINGS_METRICS: dict[str, dict[str, str]] = {
    "space_temp_c": {"unit": "°C", "label": "Space temperature"},
    "hvac_load_pct": {"unit": "%", "label": "HVAC load"},
    "power_draw_kw": {"unit": "kW", "label": "Power draw"},
    # Discrete states encoded as float (Telemetry.value is float).
    "fire_panel_ok": {"unit": "0-1", "label": "Fire panel OK"},
    "service_up": {"unit": "0-1", "label": "Service up"},
}

# Per-type subsets — DOMAIN_CONTRACT.md §2 (U1 default; no optional admin hvac_load).
ASSET_TYPE_METRICS: dict[str, list[str]] = {
    "admin_block": ["space_temp_c", "power_draw_kw", "service_up"],
    "hvac_plant": ["space_temp_c", "hvac_load_pct", "power_draw_kw"],
    "fire_system": ["fire_panel_ok", "power_draw_kw"],
    "utility_block": ["service_up", "power_draw_kw"],
}

# Metric key → Asset.profile field for future live state mirroring.
PROFILE_FIELD_BY_METRIC: dict[str, str] = {
    "space_temp_c": "space_temp_c",
    "hvac_load_pct": "hvac_load_pct",
    "power_draw_kw": "power_draw_kw",
    "fire_panel_ok": "fire_panel_ok",
    "service_up": "service_up",
}

_DEFAULT_ASSET_METRICS: list[str] = list(BUILDINGS_METRICS.keys())


def metrics_for_asset_type(asset_type: str) -> list[dict[str, Any]]:
    keys = ASSET_TYPE_METRICS.get(asset_type, list(_DEFAULT_ASSET_METRICS))
    return [{"key": k, **BUILDINGS_METRICS[k]} for k in keys if k in BUILDINGS_METRICS]


def catalog() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in BUILDINGS_METRICS.items()]
