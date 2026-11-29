"""Renewables seed catalog — POC generation assets across Zones A–D.

U2.2 — assets + profile nominals + sensors via seed merge. No telemetry.
No health thresholds. No simulator.

Coordinates are illustrative corridor offsets — NOT verified plant footprints.
Numeric baselines are POC ASSUMPTION — NOT CERTIFIED PLANT METERING.

Mock ``utl-renewables`` (A+C / 59) is non-authoritative — this catalog wins.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.utilities.water.seed_catalog import CORRIDOR, ZONES

RENEWABLES_UTILITY = {
    "id": "util-renewables-01",
    "kind": "renewables",
    "name": "Renewables",
    "enabled": True,
}

# Stable Renewables asset IDs — must not collide with Water…Buildings prefixes.
RENEWABLES_ASSET_IDS: tuple[str, ...] = (
    "SOL-A-01",
    "WT-A-01",
    "INV-A-01",
    "SOL-B-01",
    "WT-B-01",
    "INV-B-01",
    "SOL-C-01",
    "WT-C-01",
    "INV-C-01",
    "SOL-D-01",
    "WT-D-01",
    "INV-D-01",
)

_EXPECTED_TYPES = ("solar_array", "wind_turbine", "inverter_station")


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
        "utility_kind": "renewables",
        "type": asset_type,
        "latitude": round(lat0 + lat_offset, 6),
        "longitude": round(lon0 + lon_offset, 6),
        # Seed baseline only — live health/condition updated in later U2 slices.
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


def _solar_array_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT CERTIFIED PLANT METERING.

    Demo corridor scale: ~250 kW array. Slightly lower irradiance / power in C/D
    for mixed-demo headroom (not a weather overwrite).
    """
    power = 250.0 if zone in {"zone-a", "zone-b"} else 230.0
    energy = 1200.0 if zone in {"zone-a", "zone-b"} else 1050.0
    irradiance = 800.0 if zone in {"zone-a", "zone-b"} else 720.0
    return {
        "nominal_active_power_kw": power,
        "nominal_energy_today_kwh": energy,
        "nominal_solar_irradiance_wm2": irradiance,
    }


def _wind_turbine_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT CERTIFIED PLANT METERING.

    Demo corridor scale: ~500 kW turbine. Mid-range wind nominal; C/D slightly
    lower power / higher wind for degrading-zone demo headroom.
    """
    power = 500.0 if zone in {"zone-a", "zone-b"} else 460.0
    energy = 2400.0 if zone in {"zone-a", "zone-b"} else 2100.0
    wind = 8.0 if zone in {"zone-a", "zone-b"} else 9.5
    return {
        "nominal_active_power_kw": power,
        "nominal_energy_today_kwh": energy,
        "nominal_wind_speed_ms": wind,
    }


def _inverter_station_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT CERTIFIED PLANT METERING.

    Demo corridor scale: ~750 kW station / ~96% efficiency. Online at seed.
    C/D slightly lower efficiency for mixed-demo headroom.
    """
    power = 750.0 if zone in {"zone-a", "zone-b"} else 720.0
    efficiency = 96.0 if zone in {"zone-a", "zone-b"} else 94.5
    return {
        "nominal_active_power_kw": power,
        "nominal_inverter_efficiency_pct": efficiency,
        "inverter_online": 1.0,
    }


def _zone_assets(
    *,
    zone_code: str,
    zone: str,
    lat_base: float,
    lon_base: float,
    risk: str,
    dates: tuple[tuple[date, date], tuple[date, date], tuple[date, date]],
) -> list[dict[str, Any]]:
    """Three Renewables assets for one zone — offsets staggered near zone origin."""
    sol_m, wt_m, inv_m = dates
    return [
        _asset(
            asset_id=f"SOL-{zone_code}-01",
            name=f"Zone {zone_code} Solar Array S1",
            zone=zone,
            asset_type="solar_array",
            lat_offset=lat_base,
            lon_offset=lon_base,
            criticality="high",
            risk=risk,
            weather_exposure="high",
            backup="none",
            recovery_priority=2,
            profile=_solar_array_profile(zone=zone),
            last_maintenance=sol_m[0],
            next_inspection=sol_m[1],
        ),
        _asset(
            asset_id=f"WT-{zone_code}-01",
            name=f"Zone {zone_code} Wind Turbine W1",
            zone=zone,
            asset_type="wind_turbine",
            lat_offset=lat_base + 0.0006,
            lon_offset=lon_base + 0.0005,
            criticality="high",
            risk=risk,
            weather_exposure="high",
            backup="none",
            recovery_priority=2,
            profile=_wind_turbine_profile(zone=zone),
            last_maintenance=wt_m[0],
            next_inspection=wt_m[1],
        ),
        _asset(
            asset_id=f"INV-{zone_code}-01",
            name=f"Zone {zone_code} Inverter Station I1",
            zone=zone,
            asset_type="inverter_station",
            lat_offset=lat_base + 0.0012,
            lon_offset=lon_base + 0.0010,
            criticality="very-high",
            risk=risk,
            # Sheltered / station building — planning metadata only (DOMAIN_CONTRACT §4).
            weather_exposure="low",
            backup="partial",
            recovery_priority=1,
            profile=_inverter_station_profile(zone=zone),
            last_maintenance=inv_m[0],
            next_inspection=inv_m[1],
        ),
    ]


# Offsets distinct from Water…Buildings near the same zone origins.
RENEWABLES_ASSETS: list[dict[str, Any]] = [
    *_zone_assets(
        zone_code="A",
        zone="zone-a",
        lat_base=0.018,
        lon_base=0.014,
        risk="low",
        dates=(
            (date(2026, 1, 10), date(2026, 7, 10)),
            (date(2026, 1, 22), date(2026, 7, 22)),
            (date(2026, 2, 4), date(2026, 8, 4)),
        ),
    ),
    *_zone_assets(
        zone_code="B",
        zone="zone-b",
        lat_base=0.018,
        lon_base=-0.014,
        risk="low",
        dates=(
            (date(2025, 12, 12), date(2026, 6, 12)),
            (date(2025, 12, 24), date(2026, 6, 24)),
            (date(2026, 1, 8), date(2026, 7, 8)),
        ),
    ),
    *_zone_assets(
        zone_code="C",
        zone="zone-c",
        lat_base=-0.017,
        lon_base=0.015,
        risk="medium",
        dates=(
            (date(2025, 11, 14), date(2026, 5, 14)),
            (date(2025, 11, 28), date(2026, 5, 28)),
            (date(2025, 12, 10), date(2026, 6, 10)),
        ),
    ),
    *_zone_assets(
        zone_code="D",
        zone="zone-d",
        lat_base=-0.0175,
        lon_base=-0.0145,
        risk="medium",
        dates=(
            (date(2025, 10, 18), date(2026, 4, 18)),
            (date(2025, 10, 30), date(2026, 4, 30)),
            (date(2025, 11, 12), date(2026, 5, 12)),
        ),
    ),
]

assert {a["id"] for a in RENEWABLES_ASSETS} == set(RENEWABLES_ASSET_IDS)
assert len(RENEWABLES_ASSETS) == 12
assert {a["type"] for a in RENEWABLES_ASSETS} == set(_EXPECTED_TYPES)
assert {a["zone_id"] for a in RENEWABLES_ASSETS} == {
    "zone-a",
    "zone-b",
    "zone-c",
    "zone-d",
}
assert CORRIDOR["id"] == "corridor-01"
