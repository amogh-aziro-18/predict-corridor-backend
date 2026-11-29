"""Buildings seed catalog — POC facility assets across Zones A–D.

U1.2 — assets + profile nominals + sensors via seed merge. No telemetry.
No health thresholds. No simulator.

Coordinates are illustrative corridor offsets — NOT verified facility footprints.
Numeric baselines are POC ASSUMPTION — NOT FACILITIES / BMS ENGINEERING STANDARD.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.utilities.water.seed_catalog import CORRIDOR, ZONES

BUILDINGS_UTILITY = {
    "id": "util-buildings-01",
    "kind": "buildings",
    "name": "Buildings",
    "enabled": True,
}

# Stable Buildings asset IDs — must not collide with Water/Power/Gas/Comm/Road prefixes.
BUILDINGS_ASSET_IDS: tuple[str, ...] = (
    "ADM-A-01",
    "HVAC-A-01",
    "FIRE-A-01",
    "UTIL-A-01",
    "ADM-B-01",
    "HVAC-B-01",
    "FIRE-B-01",
    "UTIL-B-01",
    "ADM-C-01",
    "HVAC-C-01",
    "FIRE-C-01",
    "UTIL-C-01",
    "ADM-D-01",
    "HVAC-D-01",
    "FIRE-D-01",
    "UTIL-D-01",
)

_EXPECTED_TYPES = ("admin_block", "hvac_plant", "fire_system", "utility_block")


def _zone_origin(zone_id: str) -> tuple[float, float]:
    for z in ZONES:
        if z["id"] == zone_id:
            origin = z.get("origin")
            if isinstance(origin, tuple) and len(origin) == 2:
                return float(origin[0]), float(origin[1])
    return 28.6120, 77.2090


def _asset(
    *,
    asset_id: str,
    name: str,
    zone: str,
    asset_type: str,
    lat_offset: float,
    lon_offset: float,
    criticality: str,
    risk: str,
    backup: str,
    recovery_priority: int,
    profile: dict[str, Any],
    last_maintenance: date,
    next_inspection: date,
) -> dict[str, Any]:
    lat0, lon0 = _zone_origin(zone)
    return {
        "id": asset_id,
        "name": name,
        "zone_id": zone,
        "utility_kind": "buildings",
        "type": asset_type,
        "latitude": round(lat0 + lat_offset, 6),
        "longitude": round(lon0 + lon_offset, 6),
        # Seed baseline only — live health/condition updated in later U1 slices.
        "status": "operational",
        "health": 100.0,
        "risk": risk,
        "weather_exposure": "medium" if zone == "zone-c" else "low",
        "flood_risk": "medium" if zone in {"zone-b", "zone-c"} else "low",
        "criticality": criticality,
        "backup": backup,
        "recovery_priority": recovery_priority,
        "last_maintenance": last_maintenance,
        "next_inspection": next_inspection,
        "predicted_failure_days": None,
        "confidence": 0.0,
        "profile": profile,
    }


def _admin_block_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT FACILITIES / BMS ENGINEERING STANDARD.

    Nominals sized for a future Buildings simulator (U1.3), not comfort setpoints.
    Slightly warmer / higher draw in C/D for mixed-demo headroom.
    """
    temp = 24.0 if zone in {"zone-a", "zone-b"} else 27.0
    draw = 45.0 if zone in {"zone-a", "zone-b"} else 55.0
    return {
        "nominal_space_temp_c": temp,
        "nominal_power_draw_kw": draw,
        "service_up": 1.0,
    }


def _hvac_plant_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT FACILITIES / BMS ENGINEERING STANDARD.

    Higher load / draw in C/D for mixed-demo headroom.
    """
    temp = 22.0 if zone in {"zone-a", "zone-b"} else 26.0
    load = 55.0 if zone in {"zone-a", "zone-b"} else 72.0
    draw = 120.0 if zone in {"zone-a", "zone-b"} else 150.0
    return {
        "nominal_space_temp_c": temp,
        "nominal_hvac_load_pct": load,
        "nominal_power_draw_kw": draw,
    }


def _fire_system_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT LIFE-SAFETY / FIRE-CODE STANDARD.

    Panel OK + modest panel power draw; C/D slightly higher draw for demo headroom.
    """
    draw = 2.5 if zone in {"zone-a", "zone-b"} else 3.5
    return {
        "fire_panel_ok": 1.0,
        "nominal_power_draw_kw": draw,
    }


def _utility_block_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT FACILITIES / BMS ENGINEERING STANDARD.
    """
    draw = 35.0 if zone in {"zone-a", "zone-b"} else 48.0
    return {
        "service_up": 1.0,
        "nominal_power_draw_kw": draw,
    }


def _zone_assets(
    *,
    zone_code: str,
    zone: str,
    lat_base: float,
    lon_base: float,
    risk: str,
    dates: tuple[tuple[date, date], tuple[date, date], tuple[date, date], tuple[date, date]],
) -> list[dict[str, Any]]:
    """Four Buildings assets for one zone — offsets staggered near zone origin."""
    adm_m, hvac_m, fire_m, util_m = dates
    return [
        _asset(
            asset_id=f"ADM-{zone_code}-01",
            name=f"Zone {zone_code} Admin Block A1",
            zone=zone,
            asset_type="admin_block",
            lat_offset=lat_base,
            lon_offset=lon_base,
            criticality="high",
            risk=risk,
            backup="partial",
            recovery_priority=2,
            profile=_admin_block_profile(zone=zone),
            last_maintenance=adm_m[0],
            next_inspection=adm_m[1],
        ),
        _asset(
            asset_id=f"HVAC-{zone_code}-01",
            name=f"Zone {zone_code} HVAC Plant H1",
            zone=zone,
            asset_type="hvac_plant",
            lat_offset=lat_base + 0.0005,
            lon_offset=lon_base + 0.0004,
            criticality="very-high",
            risk=risk,
            backup="partial",
            recovery_priority=1,
            profile=_hvac_plant_profile(zone=zone),
            last_maintenance=hvac_m[0],
            next_inspection=hvac_m[1],
        ),
        _asset(
            asset_id=f"FIRE-{zone_code}-01",
            name=f"Zone {zone_code} Fire System F1",
            zone=zone,
            asset_type="fire_system",
            lat_offset=lat_base + 0.0010,
            lon_offset=lon_base + 0.0008,
            criticality="very-high",
            risk=risk,
            backup="none",
            recovery_priority=1,
            profile=_fire_system_profile(zone=zone),
            last_maintenance=fire_m[0],
            next_inspection=fire_m[1],
        ),
        _asset(
            asset_id=f"UTIL-{zone_code}-01",
            name=f"Zone {zone_code} Utility Block U1",
            zone=zone,
            asset_type="utility_block",
            lat_offset=lat_base + 0.0015,
            lon_offset=lon_base + 0.0012,
            criticality="high",
            risk=risk,
            backup="partial",
            recovery_priority=2,
            profile=_utility_block_profile(zone=zone),
            last_maintenance=util_m[0],
            next_inspection=util_m[1],
        ),
    ]


# Offsets distinct from Water/Power/Gas/Comm/Road near the same zone origins.
BUILDINGS_ASSETS: list[dict[str, Any]] = [
    *_zone_assets(
        zone_code="A",
        zone="zone-a",
        lat_base=0.012,
        lon_base=0.008,
        risk="low",
        dates=(
            (date(2026, 1, 8), date(2026, 7, 8)),
            (date(2026, 1, 20), date(2026, 7, 20)),
            (date(2026, 2, 2), date(2026, 8, 2)),
            (date(2026, 2, 14), date(2026, 8, 14)),
        ),
    ),
    *_zone_assets(
        zone_code="B",
        zone="zone-b",
        lat_base=0.012,
        lon_base=-0.008,
        risk="low",
        dates=(
            (date(2025, 12, 10), date(2026, 6, 10)),
            (date(2025, 12, 22), date(2026, 6, 22)),
            (date(2026, 1, 5), date(2026, 7, 5)),
            (date(2026, 1, 18), date(2026, 7, 18)),
        ),
    ),
    *_zone_assets(
        zone_code="C",
        zone="zone-c",
        lat_base=-0.011,
        lon_base=0.009,
        risk="medium",
        dates=(
            (date(2025, 11, 12), date(2026, 5, 12)),
            (date(2025, 11, 25), date(2026, 5, 25)),
            (date(2025, 12, 8), date(2026, 6, 8)),
            (date(2025, 12, 20), date(2026, 6, 20)),
        ),
    ),
    *_zone_assets(
        zone_code="D",
        zone="zone-d",
        lat_base=-0.0115,
        lon_base=-0.0085,
        risk="medium",
        dates=(
            (date(2025, 10, 15), date(2026, 4, 15)),
            (date(2025, 10, 28), date(2026, 4, 28)),
            (date(2025, 11, 10), date(2026, 5, 10)),
            (date(2025, 11, 22), date(2026, 5, 22)),
        ),
    ),
]

assert {a["id"] for a in BUILDINGS_ASSETS} == set(BUILDINGS_ASSET_IDS)
assert len(BUILDINGS_ASSETS) == 16
assert {a["type"] for a in BUILDINGS_ASSETS} == set(_EXPECTED_TYPES)
assert CORRIDOR["id"] == "corridor-01"
