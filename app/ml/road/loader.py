"""Load Road segment telemetry from PostgreSQL for congestion dataset prep.

Phase R5.1 — retrieval only. Never loads Water/Power/Gas/Communications.
Junctions are excluded (no congestion_index target).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.domain.repositories.telemetry_repository import TelemetryRepository
from app.ml.common import ensure_utc_bounds
from app.ml.road.constants import (
    DEFAULT_HISTORY_LIMIT,
    FORECAST_METRIC_KEYS,
    HISTORY_ROWS_PER_ASSET,
    ROAD_SEGMENT_ASSET_TYPE,
    ROAD_UTILITY_KIND,
)


def resolve_road_segment_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Road ``road_segment`` asset IDs only (junctions excluded).

    Optional ``asset_id`` validates type/utility and returns ``[asset_id]`` or [].
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != ROAD_UTILITY_KIND:
            return []
        if asset.type != ROAD_SEGMENT_ASSET_TYPE:
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return [
        a.id
        for a in assets.list(
            utility_kind=ROAD_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=ROAD_SEGMENT_ASSET_TYPE,
        )
    ]


def load_road_segment_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted Road segment attributes for panel context (not model labels)."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != ROAD_UTILITY_KIND or asset.type != ROAD_SEGMENT_ASSET_TYPE:
        return None
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
    }


def load_road_segment_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological Road segment forecast metrics from PostgreSQL.

    Loads a newest-window per segment independently so one busy asset cannot
    starve others under a global LIMIT (Power transformer loader pattern).

    Always constrains ``utility_kind="road"`` and segment asset IDs only.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_road_segment_asset_ids(db, zone_id=zone_id, asset_id=asset_id)
    if not asset_ids:
        return [], []

    repo = TelemetryRepository(db)
    metric_keys = list(FORECAST_METRIC_KEYS)
    per_asset = max(
        HISTORY_ROWS_PER_ASSET,
        limit // max(1, len(asset_ids)),
    )

    rows: list[dict[str, Any]] = []
    for aid in asset_ids:
        rows.extend(
            repo.history_rows(
                asset_id=aid,
                metric_keys=metric_keys,
                utility_kind=ROAD_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


__all__ = [
    "load_road_segment_context",
    "load_road_segment_telemetry",
    "resolve_road_segment_asset_ids",
]
