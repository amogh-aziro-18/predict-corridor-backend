"""Road metric catalog and sensor mapping helpers.

Phase R1 foundation — catalog only. Health thresholds belong in later phases.
POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / HIGHWAY-DESIGN STANDARD.

Metric keys are frozen for the Road MVP. Do not rename silently.
"""

from __future__ import annotations

from typing import Any

# Canonical Road metric keys (sensors, future simulator, telemetry).
ROAD_METRICS: dict[str, dict[str, str]] = {
    "avg_speed_kmh": {"unit": "km/h", "label": "Average speed"},
    "traffic_volume_vph": {"unit": "vehicles/hour", "label": "Traffic volume"},
    "congestion_index": {"unit": "0-1", "label": "Congestion index"},
    "surface_condition_index": {"unit": "0-100", "label": "Surface condition"},
    "lane_availability": {"unit": "0-1", "label": "Lane availability"},
}

# Per R0 contract: segments carry the full MVP set; junctions carry lane capacity only.
_SEGMENT_METRICS: list[str] = [
    "avg_speed_kmh",
    "traffic_volume_vph",
    "congestion_index",
    "surface_condition_index",
    "lane_availability",
]

_JUNCTION_METRICS: list[str] = [
    "lane_availability",
]

ASSET_TYPE_METRICS: dict[str, list[str]] = {
    "road_segment": list(_SEGMENT_METRICS),
    "junction": list(_JUNCTION_METRICS),
}

# Metric key → Asset.profile field for future live-state mirroring (R2+).
PROFILE_FIELD_BY_METRIC: dict[str, str] = {
    "avg_speed_kmh": "avg_speed_kmh",
    "traffic_volume_vph": "traffic_volume_vph",
    "congestion_index": "congestion_index",
    "surface_condition_index": "surface_condition_index",
    "lane_availability": "lane_availability",
}


def metrics_for_asset_type(asset_type: str) -> list[dict[str, Any]]:
    keys = ASSET_TYPE_METRICS.get(asset_type, list(_SEGMENT_METRICS))
    return [{"key": k, **ROAD_METRICS[k]} for k in keys if k in ROAD_METRICS]


def catalog() -> list[dict[str, Any]]:
    return [{"key": k, **v} for k, v in ROAD_METRICS.items()]
