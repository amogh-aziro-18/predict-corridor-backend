"""Airport seed catalog — POC airside-adjacent assets across Zones A–D.

U3.2 — assets + profile nominals + sensors via seed merge. No telemetry.
No health thresholds. No simulator.

Coordinates are illustrative corridor offsets — NOT verified airside footprints.
Numeric baselines are POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.

Mock ``utl-airport`` (zone-c-only catalog) is non-authoritative — this catalog wins.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.utilities.water.seed_catalog import CORRIDOR, ZONES

AIRPORT_UTILITY = {
    "id": "util-airport-01",
    "kind": "airport",
    "name": "Airport",
    "enabled": True,
}

# Stable Airport asset IDs — must not collide with Water…Renewables prefixes.
AIRPORT_ASSET_IDS: tuple[str, ...] = (
    "RWY-A-01",
    "FUEL-A-01",
    "TRM-A-01",
    "APR-A-01",
    "RWY-B-01",
    "FUEL-B-01",
    "TRM-B-01",
    "APR-B-01",
    "RWY-C-01",
    "FUEL-C-01",
    "TRM-C-01",
    "APR-C-01",
    "RWY-D-01",
    "FUEL-D-01",
    "TRM-D-01",
    "APR-D-01",
)

_EXPECTED_TYPES = (
    "airfield_lighting",
    "fuel_farm",
    "terminal_hvac",
    "apron_drainage",
)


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
    weather_exposure: str,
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
        "utility_kind": "airport",
        "type": asset_type,
        "latitude": round(lat0 + lat_offset, 6),
        "longitude": round(lon0 + lon_offset, 6),
        # Seed baseline only — live health/condition updated in later U3 slices.
        "status": "operational",
        "health": 100.0,
        "risk": risk,
        "weather_exposure": weather_exposure,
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


def _airfield_lighting_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.

    Demo corridor scale: ~25 kW lighting circuit. Slightly lower in C/D for
    mixed-demo headroom. Discrete lighting_ok at seed.
    """
    power = 25.0 if zone in {"zone-a", "zone-b"} else 22.0
    return {
        "nominal_power_draw_kw": power,
        "lighting_ok": 1.0,
    }


def _fuel_farm_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.

    Demo corridor scale: ~70% fuel level / ~20 kW station draw. C/D slightly
    lower level / power for mixed-demo headroom. Discrete fuel_system_ok at seed.
    """
    level = 70.0 if zone in {"zone-a", "zone-b"} else 62.0
    power = 20.0 if zone in {"zone-a", "zone-b"} else 18.0
    return {
        "nominal_power_draw_kw": power,
        "nominal_fuel_level_pct": level,
        "fuel_system_ok": 1.0,
    }


def _terminal_hvac_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.

    Demo corridor scale: ~24 °C / ~55% HVAC load / ~120 kW. C/D slightly higher
    load / power for mixed-demo headroom.
    """
    temp = 24.0 if zone in {"zone-a", "zone-b"} else 25.5
    load = 55.0 if zone in {"zone-a", "zone-b"} else 62.0
    power = 120.0 if zone in {"zone-a", "zone-b"} else 130.0
    return {
        "nominal_power_draw_kw": power,
        "nominal_space_temp_c": temp,
        "nominal_hvac_load_pct": load,
    }


def _apron_drainage_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING.

    Demo corridor scale: ~35% drainage level / ~8 kW. C/D slightly higher level
    for mixed-demo headroom. Discrete pump_online at seed.
    """
    level = 35.0 if zone in {"zone-a", "zone-b"} else 42.0
    power = 8.0 if zone in {"zone-a", "zone-b"} else 9.0
    return {
        "nominal_power_draw_kw": power,
        "nominal_drainage_level_pct": level,
        "pump_online": 1.0,
    }


def _zone_assets(
    *,
    zone_code: str,
    zone: str,
    lat_base: float,
    lon_base: float,
    risk: str,
    dates: tuple[
        tuple[date, date],
        tuple[date, date],
        tuple[date, date],
        tuple[date, date],
    ],
) -> list[dict[str, Any]]:
    """Four Airport assets for one zone — offsets staggered near zone origin."""
    rwy_m, fuel_m, trm_m, apr_m = dates
    return [
        _asset(
            asset_id=f"RWY-{zone_code}-01",
            name=f"Zone {zone_code} Airfield Lighting L1",
            zone=zone,
            asset_type="airfield_lighting",
            lat_offset=lat_base,
            lon_offset=lon_base,
            criticality="very-high",
            risk=risk,
            weather_exposure="high",
            backup="partial",
            recovery_priority=1,
            profile=_airfield_lighting_profile(zone=zone),
            last_maintenance=rwy_m[0],
            next_inspection=rwy_m[1],
        ),
        _asset(
            asset_id=f"FUEL-{zone_code}-01",
            name=f"Zone {zone_code} Fuel Farm F1",
            zone=zone,
            asset_type="fuel_farm",
            lat_offset=lat_base + 0.0005,
            lon_offset=lon_base + 0.0004,
            criticality="very-high",
            risk=risk,
            # Sheltered farm — planning metadata only (DOMAIN_CONTRACT §4).
            weather_exposure="low",
            backup="partial",
            recovery_priority=1,
            profile=_fuel_farm_profile(zone=zone),
            last_maintenance=fuel_m[0],
            next_inspection=fuel_m[1],
        ),
        _asset(
            asset_id=f"TRM-{zone_code}-01",
            name=f"Zone {zone_code} Terminal HVAC T1",
            zone=zone,
            asset_type="terminal_hvac",
            lat_offset=lat_base + 0.0010,
            lon_offset=lon_base + 0.0008,
            criticality="high",
            risk=risk,
            weather_exposure="high",
            backup="partial",
            recovery_priority=2,
            profile=_terminal_hvac_profile(zone=zone),
            last_maintenance=trm_m[0],
            next_inspection=trm_m[1],
        ),
        _asset(
            asset_id=f"APR-{zone_code}-01",
            name=f"Zone {zone_code} Apron Drainage D1",
            zone=zone,
            asset_type="apron_drainage",
            lat_offset=lat_base + 0.0015,
            lon_offset=lon_base + 0.0012,
            criticality="high",
            risk=risk,
            weather_exposure="high",
            backup="none",
            recovery_priority=2,
            profile=_apron_drainage_profile(zone=zone),
            last_maintenance=apr_m[0],
            next_inspection=apr_m[1],
        ),
    ]


# Offsets distinct from Water…Renewables near the same zone origins.
AIRPORT_ASSETS: list[dict[str, Any]] = [
    *_zone_assets(
        zone_code="A",
        zone="zone-a",
        lat_base=0.024,
        lon_base=0.020,
        risk="low",
        dates=(
            (date(2026, 1, 12), date(2026, 7, 12)),
            (date(2026, 1, 24), date(2026, 7, 24)),
            (date(2026, 2, 6), date(2026, 8, 6)),
            (date(2026, 2, 18), date(2026, 8, 18)),
        ),
    ),
    *_zone_assets(
        zone_code="B",
        zone="zone-b",
        lat_base=0.024,
        lon_base=-0.020,
        risk="low",
        dates=(
            (date(2025, 12, 14), date(2026, 6, 14)),
            (date(2025, 12, 26), date(2026, 6, 26)),
            (date(2026, 1, 10), date(2026, 7, 10)),
            (date(2026, 1, 20), date(2026, 7, 20)),
        ),
    ),
    *_zone_assets(
        zone_code="C",
        zone="zone-c",
        lat_base=-0.023,
        lon_base=0.021,
        risk="medium",
        dates=(
            (date(2025, 11, 16), date(2026, 5, 16)),
            (date(2025, 11, 30), date(2026, 5, 30)),
            (date(2025, 12, 12), date(2026, 6, 12)),
            (date(2025, 12, 22), date(2026, 6, 22)),
        ),
    ),
    *_zone_assets(
        zone_code="D",
        zone="zone-d",
        lat_base=-0.0235,
        lon_base=-0.0205,
        risk="medium",
        dates=(
            (date(2025, 10, 20), date(2026, 4, 20)),
            (date(2025, 11, 1), date(2026, 5, 1)),
            (date(2025, 11, 14), date(2026, 5, 14)),
            (date(2025, 11, 26), date(2026, 5, 26)),
        ),
    ),
]

assert {a["id"] for a in AIRPORT_ASSETS} == set(AIRPORT_ASSET_IDS)
assert len(AIRPORT_ASSETS) == 16
assert {a["type"] for a in AIRPORT_ASSETS} == set(_EXPECTED_TYPES)
assert {a["zone_id"] for a in AIRPORT_ASSETS} == {
    "zone-a",
    "zone-b",
    "zone-c",
    "zone-d",
}
assert CORRIDOR["id"] == "corridor-01"
