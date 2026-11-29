"""Rail seed catalog — POC corridor rail assets across Zones A–D.

U4.2 — assets + profile nominals + sensors via seed merge. No telemetry.
No health thresholds. No simulator.

Coordinates are illustrative corridor offsets — NOT verified track geometry.
Numeric baselines are POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.

Mock ``utl-rail`` (zone-b/d-only catalog) is non-authoritative — this catalog wins.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.utilities.water.seed_catalog import CORRIDOR, ZONES

RAIL_UTILITY = {
    "id": "util-rail-01",
    "kind": "rail",
    "name": "Rail",
    "enabled": True,
}

# Stable Rail asset IDs — must not collide with Water…Airport prefixes.
RAIL_ASSET_IDS: tuple[str, ...] = (
    "SIG-A-01",
    "TRAC-A-01",
    "SID-A-01",
    "SIG-B-01",
    "TRAC-B-01",
    "SID-B-01",
    "SIG-C-01",
    "TRAC-C-01",
    "SID-C-01",
    "SIG-D-01",
    "TRAC-D-01",
    "SID-D-01",
)

_EXPECTED_TYPES = (
    "signalling_cabin",
    "traction_substation",
    "freight_siding",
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
        "utility_kind": "rail",
        "type": asset_type,
        "latitude": round(lat0 + lat_offset, 6),
        "longitude": round(lon0 + lon_offset, 6),
        # Seed baseline only — live health/condition updated in later U4 slices.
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


def _signalling_cabin_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT RAILWAY / CENELEC CERTIFIED.

    Demo corridor scale: ~12 kW cabin draw. Slightly lower in C/D for
    mixed-demo headroom. Discrete signal_ok / interlocking_ok at seed.
    """
    power = 12.0 if zone in {"zone-a", "zone-b"} else 10.5
    return {
        "nominal_power_draw_kw": power,
        "signal_ok": 1.0,
        "interlocking_ok": 1.0,
    }


def _traction_substation_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT RAILWAY / CENELEC CERTIFIED.

    Demo corridor scale: ~55% traction load / ~25 kV / ~180 kW. C/D slightly
    higher load / power for mixed-demo headroom. Discrete substation_online at seed.
    """
    load = 55.0 if zone in {"zone-a", "zone-b"} else 62.0
    voltage = 25.0 if zone in {"zone-a", "zone-b"} else 24.5
    power = 180.0 if zone in {"zone-a", "zone-b"} else 195.0
    return {
        "nominal_power_draw_kw": power,
        "nominal_traction_load_pct": load,
        "nominal_voltage_kv": voltage,
        "substation_online": 1.0,
    }


def _freight_siding_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT RAILWAY / CENELEC CERTIFIED.

    Demo corridor scale: ~40% siding occupancy / ~6 kW. C/D slightly higher
    occupancy for mixed-demo headroom.
    """
    occupancy = 40.0 if zone in {"zone-a", "zone-b"} else 48.0
    power = 6.0 if zone in {"zone-a", "zone-b"} else 7.0
    return {
        "nominal_power_draw_kw": power,
        "nominal_siding_occupancy_pct": occupancy,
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
    ],
) -> list[dict[str, Any]]:
    """Three Rail assets for one zone — offsets staggered near zone origin."""
    sig_m, trac_m, sid_m = dates
    return [
        _asset(
            asset_id=f"SIG-{zone_code}-01",
            name=f"Zone {zone_code} Signalling Cabin S1",
            zone=zone,
            asset_type="signalling_cabin",
            lat_offset=lat_base,
            lon_offset=lon_base,
            criticality="very-high",
            risk=risk,
            weather_exposure="high",
            backup="partial",
            recovery_priority=1,
            profile=_signalling_cabin_profile(zone=zone),
            last_maintenance=sig_m[0],
            next_inspection=sig_m[1],
        ),
        _asset(
            asset_id=f"TRAC-{zone_code}-01",
            name=f"Zone {zone_code} Traction Substation T1",
            zone=zone,
            asset_type="traction_substation",
            lat_offset=lat_base + 0.0005,
            lon_offset=lon_base + 0.0004,
            criticality="very-high",
            risk=risk,
            weather_exposure="low",
            backup="partial",
            recovery_priority=1,
            profile=_traction_substation_profile(zone=zone),
            last_maintenance=trac_m[0],
            next_inspection=trac_m[1],
        ),
        _asset(
            asset_id=f"SID-{zone_code}-01",
            name=f"Zone {zone_code} Freight Siding Y1",
            zone=zone,
            asset_type="freight_siding",
            lat_offset=lat_base + 0.0010,
            lon_offset=lon_base + 0.0008,
            criticality="high",
            risk=risk,
            weather_exposure="high",
            backup="none",
            recovery_priority=2,
            profile=_freight_siding_profile(zone=zone),
            last_maintenance=sid_m[0],
            next_inspection=sid_m[1],
        ),
    ]


# Offsets distinct from Water…Airport near the same zone origins.
RAIL_ASSETS: list[dict[str, Any]] = [
    *_zone_assets(
        zone_code="A",
        zone="zone-a",
        lat_base=0.028,
        lon_base=0.024,
        risk="low",
        dates=(
            (date(2026, 1, 8), date(2026, 7, 8)),
            (date(2026, 1, 20), date(2026, 7, 20)),
            (date(2026, 2, 2), date(2026, 8, 2)),
        ),
    ),
    *_zone_assets(
        zone_code="B",
        zone="zone-b",
        lat_base=0.028,
        lon_base=-0.024,
        risk="low",
        dates=(
            (date(2025, 12, 10), date(2026, 6, 10)),
            (date(2025, 12, 22), date(2026, 6, 22)),
            (date(2026, 1, 6), date(2026, 7, 6)),
        ),
    ),
    *_zone_assets(
        zone_code="C",
        zone="zone-c",
        lat_base=-0.027,
        lon_base=0.025,
        risk="medium",
        dates=(
            (date(2025, 11, 12), date(2026, 5, 12)),
            (date(2025, 11, 26), date(2026, 5, 26)),
            (date(2025, 12, 8), date(2026, 6, 8)),
        ),
    ),
    *_zone_assets(
        zone_code="D",
        zone="zone-d",
        lat_base=-0.0275,
        lon_base=-0.0245,
        risk="medium",
        dates=(
            (date(2025, 10, 16), date(2026, 4, 16)),
            (date(2025, 10, 28), date(2026, 4, 28)),
            (date(2025, 11, 10), date(2026, 5, 10)),
        ),
    ),
]

assert {a["id"] for a in RAIL_ASSETS} == set(RAIL_ASSET_IDS)
assert len(RAIL_ASSETS) == 12
assert {a["type"] for a in RAIL_ASSETS} == set(_EXPECTED_TYPES)
assert {a["zone_id"] for a in RAIL_ASSETS} == {
    "zone-a",
    "zone-b",
    "zone-c",
    "zone-d",
}
assert CORRIDOR["id"] == "corridor-01"
