"""Load Rail traction + signalling telemetry for ML dataset prep.

Forecast resolve: traction_substation / TRAC-* only (U4.13.1–13.2).
PdM resolve + load: signalling_cabin / SIG-* only (U4.13.3).
Never loads Water/Power/Gas/Communications/Road/Buildings/Renewables/Airport.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.domain.repositories.telemetry_repository import TelemetryRepository
from app.ml.common import ensure_utc_bounds
from app.ml.rail.constants import (
    DEFAULT_HISTORY_LIMIT,
    FORECAST_METRIC_KEYS,
    HISTORY_ROWS_PER_ASSET,
    PDM_HISTORY_ROWS_PER_ASSET,
    PDM_METRIC_KEYS,
    RAIL_UTILITY_KIND,
    SIGNALLING_CABIN_ASSET_ID_PREFIX,
    SIGNALLING_CABIN_ASSET_TYPE,
    TRACTION_SUBSTATION_ASSET_ID_PREFIX,
    TRACTION_SUBSTATION_ASSET_TYPE,
)


def resolve_traction_substation_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Rail ``traction_substation`` asset IDs only (SIG/SID excluded).

    Optional ``asset_id`` validates type/utility (and TRAC- prefix) and returns
    ``[asset_id]`` or [].
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != RAIL_UTILITY_KIND:
            return []
        if asset.type != TRACTION_SUBSTATION_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(TRACTION_SUBSTATION_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return [
        a.id
        for a in assets.list(
            utility_kind=RAIL_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=TRACTION_SUBSTATION_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(TRACTION_SUBSTATION_ASSET_ID_PREFIX)
    ]


def resolve_signalling_cabin_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Rail ``signalling_cabin`` asset IDs only (SIG- prefix).

    Thin stub for U4.13.3 PdM — TRAC / SID are never included.
    Never resolves non-rail utilities.
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != RAIL_UTILITY_KIND:
            return []
        if asset.type != SIGNALLING_CABIN_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(SIGNALLING_CABIN_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return sorted(
        a.id
        for a in assets.list(
            utility_kind=RAIL_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=SIGNALLING_CABIN_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(SIGNALLING_CABIN_ASSET_ID_PREFIX)
    )


def load_traction_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted traction substation attributes for panel context (not model labels)."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if (
        asset.utility_kind != RAIL_UTILITY_KIND
        or asset.type != TRACTION_SUBSTATION_ASSET_TYPE
    ):
        return None
    if not str(asset.id).upper().startswith(TRACTION_SUBSTATION_ASSET_ID_PREFIX):
        return None
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
    }


def load_traction_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological traction forecast metrics from PostgreSQL.

    Loads a newest-window per TRAC independently so one busy asset cannot
    starve others under a global LIMIT (Airport / Buildings loader pattern).

    Always constrains ``utility_kind="rail"`` and traction asset IDs only.
    Never mixes assets into one summed series. Never loads peer-utility telemetry.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_traction_substation_asset_ids(
        db, zone_id=zone_id, asset_id=asset_id
    )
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
                utility_kind=RAIL_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


def load_signalling_cabin_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted signalling-cabin attributes + profile nominals for PdM panels."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != RAIL_UTILITY_KIND:
        return None
    if asset.type != SIGNALLING_CABIN_ASSET_TYPE:
        return None
    if not str(asset.id).upper().startswith(SIGNALLING_CABIN_ASSET_ID_PREFIX):
        return None
    profile = dict(asset.profile or {}) if isinstance(asset.profile, dict) else {}
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
        "criticality": asset.criticality or "high",
        "nominal_power_draw_kw": profile.get("nominal_power_draw_kw"),
    }


def load_signalling_cabin_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological signalling-cabin PdM metrics from PostgreSQL.

    Always constrains ``utility_kind="rail"`` and SIG-* asset IDs only.
    Never loads TRAC/SID or peer-utility telemetry.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_signalling_cabin_asset_ids(
        db, zone_id=zone_id, asset_id=asset_id
    )
    if not asset_ids:
        return [], []

    repo = TelemetryRepository(db)
    metric_keys = list(PDM_METRIC_KEYS)
    per_asset = max(
        PDM_HISTORY_ROWS_PER_ASSET,
        limit // max(1, len(asset_ids)),
    )

    rows: list[dict[str, Any]] = []
    for aid in asset_ids:
        rows.extend(
            repo.history_rows(
                asset_id=aid,
                metric_keys=metric_keys,
                utility_kind=RAIL_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


__all__ = [
    "load_signalling_cabin_context",
    "load_signalling_cabin_telemetry",
    "load_traction_context",
    "load_traction_telemetry",
    "resolve_signalling_cabin_asset_ids",
    "resolve_traction_substation_asset_ids",
]
