"""Load Airport terminal HVAC + fuel-farm telemetry for ML dataset prep.

Forecast resolve: terminal_hvac / TRM-* only (U3.13.1–13.2).
PdM resolve: fuel_farm / FUEL-* only (U3.13.3).
Never loads Water/Power/Gas/Communications/Road/Buildings/Renewables.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.domain.repositories.telemetry_repository import TelemetryRepository
from app.ml.airport.constants import (
    AIRPORT_UTILITY_KIND,
    DEFAULT_HISTORY_LIMIT,
    FORECAST_METRIC_KEYS,
    FUEL_FARM_ASSET_ID_PREFIX,
    FUEL_FARM_ASSET_TYPE,
    HISTORY_ROWS_PER_ASSET,
    PDM_HISTORY_ROWS_PER_ASSET,
    PDM_METRIC_KEYS,
    TERMINAL_HVAC_ASSET_ID_PREFIX,
    TERMINAL_HVAC_ASSET_TYPE,
)
from app.ml.common import ensure_utc_bounds


def resolve_terminal_hvac_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Airport ``terminal_hvac`` asset IDs only (RWY/FUEL/APR excluded).

    Optional ``asset_id`` validates type/utility (and TRM- prefix) and returns
    ``[asset_id]`` or [].
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != AIRPORT_UTILITY_KIND:
            return []
        if asset.type != TERMINAL_HVAC_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(TERMINAL_HVAC_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return [
        a.id
        for a in assets.list(
            utility_kind=AIRPORT_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=TERMINAL_HVAC_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(TERMINAL_HVAC_ASSET_ID_PREFIX)
    ]


def resolve_fuel_farm_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Airport ``fuel_farm`` asset IDs only (FUEL- prefix).

    RWY / TRM / APR are never included (DOMAIN_CONTRACT §12 PdM scope).
    Never resolves non-airport utilities.
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != AIRPORT_UTILITY_KIND:
            return []
        if asset.type != FUEL_FARM_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(FUEL_FARM_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return sorted(
        a.id
        for a in assets.list(
            utility_kind=AIRPORT_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=FUEL_FARM_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(FUEL_FARM_ASSET_ID_PREFIX)
    )


def load_terminal_hvac_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted terminal HVAC attributes for panel context (not model labels)."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != AIRPORT_UTILITY_KIND or asset.type != TERMINAL_HVAC_ASSET_TYPE:
        return None
    if not str(asset.id).upper().startswith(TERMINAL_HVAC_ASSET_ID_PREFIX):
        return None
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
    }


def load_terminal_hvac_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological terminal HVAC forecast metrics from PostgreSQL.

    Loads a newest-window per TRM independently so one busy asset cannot
    starve others under a global LIMIT (Power / Road / Buildings loader pattern).

    Always constrains ``utility_kind="airport"`` and terminal HVAC asset IDs only.
    Never mixes assets into one summed series. Never loads peer-utility telemetry.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_terminal_hvac_asset_ids(db, zone_id=zone_id, asset_id=asset_id)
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
                utility_kind=AIRPORT_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


def load_fuel_farm_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted fuel-farm attributes + profile nominals for PdM panels."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != AIRPORT_UTILITY_KIND:
        return None
    if asset.type != FUEL_FARM_ASSET_TYPE:
        return None
    if not str(asset.id).upper().startswith(FUEL_FARM_ASSET_ID_PREFIX):
        return None
    profile = dict(asset.profile or {}) if isinstance(asset.profile, dict) else {}
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
        "criticality": asset.criticality or "high",
        "nominal_fuel_level_pct": profile.get("nominal_fuel_level_pct"),
        "nominal_power_draw_kw": profile.get("nominal_power_draw_kw"),
    }


def load_fuel_farm_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological fuel-farm PdM metrics from PostgreSQL.

    Always constrains ``utility_kind="airport"`` and FUEL-* asset IDs only.
    Never loads RWY/TRM/APR or peer-utility telemetry.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_fuel_farm_asset_ids(db, zone_id=zone_id, asset_id=asset_id)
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
                utility_kind=AIRPORT_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


__all__ = [
    "load_fuel_farm_context",
    "load_fuel_farm_telemetry",
    "load_terminal_hvac_context",
    "load_terminal_hvac_telemetry",
    "resolve_fuel_farm_asset_ids",
    "resolve_terminal_hvac_asset_ids",
]
