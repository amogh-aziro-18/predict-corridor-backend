"""Road seed catalog — POC road segments and junctions across Zones A–D.

Phase R2 — assets + profile nominals + sensors via seed merge. No telemetry.
No health thresholds. No simulator.

Coordinates are illustrative corridor offsets — NOT verified real-world roads.
Numeric baselines are POC ASSUMPTION — NOT TRAFFIC-ENGINEERING STANDARD.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.utilities.water.seed_catalog import CORRIDOR, ZONES

ROAD_UTILITY = {
    "id": "util-road-01",
    "kind": "road",
    "name": "Road",
    "enabled": True,
}

# Stable Road asset IDs — must not collide with Water/Power/Gas/Communications prefixes.
ROAD_ASSET_IDS: tuple[str, ...] = (
    "RD-A-01",
    "JCT-A-01",
    "RD-B-01",
    "JCT-B-01",
    "RD-C-01",
    "JCT-C-01",
    "RD-D-01",
    "JCT-D-01",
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
        "utility_kind": "road",
        "type": asset_type,
        "latitude": round(lat0 + lat_offset, 6),
        "longitude": round(lon0 + lon_offset, 6),
        # Seed baseline only — live health/condition updated in later Road phases.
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


def _segment_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / HIGHWAY-DESIGN STANDARD.

    Nominals sized for a future Road simulator — not posted speed limits or LOS targets.
    """
    # Slightly slower / denser traffic baselines in C/D for mixed-demo headroom later.
    speed = 48.0 if zone in {"zone-a", "zone-b"} else 42.0
    volume = 900.0 if zone in {"zone-a", "zone-b"} else 1100.0
    congestion = 0.25 if zone in {"zone-a", "zone-b"} else 0.35
    surface = 88.0 if zone in {"zone-a", "zone-b"} else 80.0
    return {
        "nominal_avg_speed_kmh": speed,
        "nominal_traffic_volume_vph": volume,
        "nominal_congestion_index": congestion,
        "nominal_surface_condition_index": surface,
        "nominal_lane_availability": 1.0,
        "lanes": 2,
    }


def _junction_profile(*, zone: str) -> dict[str, Any]:
    """
    POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / HIGHWAY-DESIGN STANDARD.

    Junctions carry lane capacity only in the R1 metric contract.
    """
    availability = 1.0 if zone in {"zone-a", "zone-b"} else 0.95
    return {
        "nominal_lane_availability": availability,
        "approach_lanes": 4,
    }


ROAD_ASSETS: list[dict[str, Any]] = [
    # Zone A — offsets distinct from Gas/Power/Communications near the same origin.
    _asset(
        asset_id="RD-A-01",
        name="Zone A Arterial Segment R1",
        zone="zone-a",
        asset_type="road_segment",
        lat_offset=0.010,
        lon_offset=0.006,
        criticality="high",
        risk="low",
        backup="none",
        recovery_priority=2,
        profile=_segment_profile(zone="zone-a"),
        last_maintenance=date(2026, 1, 12),
        next_inspection=date(2026, 7, 12),
    ),
    _asset(
        asset_id="JCT-A-01",
        name="Zone A Junction J1",
        zone="zone-a",
        asset_type="junction",
        lat_offset=0.0105,
        lon_offset=0.0065,
        criticality="very-high",
        risk="low",
        backup="none",
        recovery_priority=1,
        profile=_junction_profile(zone="zone-a"),
        last_maintenance=date(2026, 2, 8),
        next_inspection=date(2026, 8, 8),
    ),
    # Zone B
    _asset(
        asset_id="RD-B-01",
        name="Zone B Arterial Segment R1",
        zone="zone-b",
        asset_type="road_segment",
        lat_offset=0.010,
        lon_offset=-0.006,
        criticality="high",
        risk="low",
        backup="none",
        recovery_priority=2,
        profile=_segment_profile(zone="zone-b"),
        last_maintenance=date(2025, 12, 18),
        next_inspection=date(2026, 6, 18),
    ),
    _asset(
        asset_id="JCT-B-01",
        name="Zone B Junction J1",
        zone="zone-b",
        asset_type="junction",
        lat_offset=0.0105,
        lon_offset=-0.0065,
        criticality="very-high",
        risk="low",
        backup="none",
        recovery_priority=1,
        profile=_junction_profile(zone="zone-b"),
        last_maintenance=date(2026, 1, 22),
        next_inspection=date(2026, 7, 22),
    ),
    # Zone C
    _asset(
        asset_id="RD-C-01",
        name="Zone C Arterial Segment R1",
        zone="zone-c",
        asset_type="road_segment",
        lat_offset=-0.009,
        lon_offset=0.007,
        criticality="high",
        risk="medium",
        backup="none",
        recovery_priority=2,
        profile=_segment_profile(zone="zone-c"),
        last_maintenance=date(2025, 11, 10),
        next_inspection=date(2026, 5, 10),
    ),
    _asset(
        asset_id="JCT-C-01",
        name="Zone C Junction J1",
        zone="zone-c",
        asset_type="junction",
        lat_offset=-0.0095,
        lon_offset=0.0075,
        criticality="very-high",
        risk="medium",
        backup="none",
        recovery_priority=1,
        profile=_junction_profile(zone="zone-c"),
        last_maintenance=date(2025, 12, 5),
        next_inspection=date(2026, 6, 5),
    ),
    # Zone D
    _asset(
        asset_id="RD-D-01",
        name="Zone D Arterial Segment R1",
        zone="zone-d",
        asset_type="road_segment",
        lat_offset=-0.0095,
        lon_offset=-0.006,
        criticality="high",
        risk="medium",
        backup="none",
        recovery_priority=2,
        profile=_segment_profile(zone="zone-d"),
        last_maintenance=date(2025, 10, 20),
        next_inspection=date(2026, 4, 20),
    ),
    _asset(
        asset_id="JCT-D-01",
        name="Zone D Junction J1",
        zone="zone-d",
        asset_type="junction",
        lat_offset=-0.010,
        lon_offset=-0.0065,
        criticality="very-high",
        risk="medium",
        backup="none",
        recovery_priority=1,
        profile=_junction_profile(zone="zone-d"),
        last_maintenance=date(2025, 11, 28),
        next_inspection=date(2026, 5, 28),
    ),
]

assert {a["id"] for a in ROAD_ASSETS} == set(ROAD_ASSET_IDS)
assert len(ROAD_ASSETS) == 8
assert CORRIDOR["id"] == "corridor-01"
