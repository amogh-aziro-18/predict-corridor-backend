"""Load Buildings HVAC plant telemetry from PostgreSQL for ML dataset prep.

Phase U1.13.1 — retrieval only. Never loads Water/Power/Gas/Communications/Road.
Admin / fire / utility_block assets are excluded (hvac_plant only).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.domain.repositories.telemetry_repository import TelemetryRepository
from app.ml.buildings.constants import (
    BUILDINGS_UTILITY_KIND,
    DEFAULT_HISTORY_LIMIT,
    FORECAST_METRIC_KEYS,
    HISTORY_ROWS_PER_ASSET,
    HVAC_PLANT_ASSET_ID_PREFIX,
    HVAC_PLANT_ASSET_TYPE,
)
from app.ml.common import ensure_utc_bounds


def resolve_hvac_plant_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Buildings ``hvac_plant`` asset IDs only (admin/fire/util excluded).

    Optional ``asset_id`` validates type/utility (and HVAC- prefix) and returns
    ``[asset_id]`` or [].
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != BUILDINGS_UTILITY_KIND:
            return []
        if asset.type != HVAC_PLANT_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(HVAC_PLANT_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return [
        a.id
        for a in assets.list(
            utility_kind=BUILDINGS_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=HVAC_PLANT_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(HVAC_PLANT_ASSET_ID_PREFIX)
    ]


def load_hvac_plant_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted HVAC plant attributes for panel context (not model labels)."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != BUILDINGS_UTILITY_KIND or asset.type != HVAC_PLANT_ASSET_TYPE:
        return None
    if not str(asset.id).upper().startswith(HVAC_PLANT_ASSET_ID_PREFIX):
        return None
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
    }


def load_hvac_plant_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological HVAC plant forecast metrics from PostgreSQL.

    Loads a newest-window per plant independently so one busy asset cannot
    starve others under a global LIMIT (Power / Road loader pattern).

    Always constrains ``utility_kind="buildings"`` and HVAC plant asset IDs only.
    Never mixes assets into one summed series.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_hvac_plant_asset_ids(db, zone_id=zone_id, asset_id=asset_id)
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
                utility_kind=BUILDINGS_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


__all__ = [
    "load_hvac_plant_context",
    "load_hvac_plant_telemetry",
    "resolve_hvac_plant_asset_ids",
]
