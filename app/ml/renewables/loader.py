"""Load Renewables generation telemetry from PostgreSQL for ML dataset prep.

Phase U2.13.1 — retrieval only. Never loads Water/Power/Gas/Communications/Road/Buildings.
Inverter stations (INV-*) are excluded from forecast resolve (DOMAIN_CONTRACT §12).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.domain.repositories.telemetry_repository import TelemetryRepository
from app.ml.common import ensure_utc_bounds
from app.ml.renewables.constants import (
    DEFAULT_HISTORY_LIMIT,
    FORECAST_METRIC_KEYS,
    GENERATION_ASSET_ID_PREFIXES,
    GENERATION_ASSET_TYPES,
    HISTORY_ROWS_PER_ASSET,
    INVERTER_STATION_ASSET_ID_PREFIX,
    INVERTER_STATION_ASSET_TYPE,
    PDM_HISTORY_ROWS_PER_ASSET,
    PDM_METRIC_KEYS,
    RENEWABLES_UTILITY_KIND,
    SOLAR_ARRAY_ASSET_ID_PREFIX,
    SOLAR_ARRAY_ASSET_TYPE,
    WIND_TURBINE_ASSET_ID_PREFIX,
    WIND_TURBINE_ASSET_TYPE,
)


def _matches_generation_prefix(asset_id: str) -> bool:
    upper = str(asset_id).upper()
    return any(upper.startswith(prefix) for prefix in GENERATION_ASSET_ID_PREFIXES)


def _prefix_for_type(asset_type: str) -> str | None:
    if asset_type == SOLAR_ARRAY_ASSET_TYPE:
        return SOLAR_ARRAY_ASSET_ID_PREFIX
    if asset_type == WIND_TURBINE_ASSET_TYPE:
        return WIND_TURBINE_ASSET_ID_PREFIX
    return None


def resolve_generation_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
    asset_type: str | None = None,
) -> list[str]:
    """
    Return Renewables ``solar_array`` + ``wind_turbine`` asset IDs only.

    INV / ``inverter_station`` assets are never included. Optional ``asset_id``
    validates utility/type/prefix and returns ``[asset_id]`` or []. Optional
    ``asset_type`` narrows to one generation type.
    """
    assets = AssetRepository(db)

    if asset_type is not None and asset_type not in GENERATION_ASSET_TYPES:
        return []

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != RENEWABLES_UTILITY_KIND:
            return []
        if asset.type not in GENERATION_ASSET_TYPES:
            return []
        if asset_type is not None and asset.type != asset_type:
            return []
        expected_prefix = _prefix_for_type(str(asset.type))
        if expected_prefix is None or not str(asset.id).upper().startswith(expected_prefix):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    types = (
        (asset_type,)
        if asset_type is not None
        else (SOLAR_ARRAY_ASSET_TYPE, WIND_TURBINE_ASSET_TYPE)
    )
    out: list[str] = []
    for atype in types:
        prefix = _prefix_for_type(atype)
        if prefix is None:
            continue
        for a in assets.list(
            utility_kind=RENEWABLES_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=atype,
        ):
            if str(a.id).upper().startswith(prefix):
                out.append(a.id)
    return sorted(out)


def load_generation_asset_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted generation asset attributes for panel context (not model labels)."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != RENEWABLES_UTILITY_KIND:
        return None
    if asset.type not in GENERATION_ASSET_TYPES:
        return None
    if not _matches_generation_prefix(asset.id):
        return None
    expected_prefix = _prefix_for_type(str(asset.type))
    if expected_prefix is None or not str(asset.id).upper().startswith(expected_prefix):
        return None
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
    }


def load_generation_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    asset_type: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological generation forecast metrics from PostgreSQL.

    Loads a newest-window per asset independently so one busy asset cannot
    starve others under a global LIMIT (Power / Road / Buildings loader pattern).

    Always constrains ``utility_kind="renewables"`` and SOL/WT asset IDs only.
    Never mixes assets into one summed series. Never loads INV assets.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_generation_asset_ids(
        db, zone_id=zone_id, asset_id=asset_id, asset_type=asset_type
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
                utility_kind=RENEWABLES_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


def resolve_inverter_asset_ids(
    db: Session,
    *,
    zone_id: str | None = None,
    asset_id: str | None = None,
) -> list[str]:
    """
    Return Renewables ``inverter_station`` asset IDs only (INV- prefix).

    SOL / WT generation assets are never included (DOMAIN_CONTRACT §12 PdM scope).
    """
    assets = AssetRepository(db)

    if asset_id is not None:
        asset = assets.get(asset_id)
        if asset is None:
            return []
        if asset.utility_kind != RENEWABLES_UTILITY_KIND:
            return []
        if asset.type != INVERTER_STATION_ASSET_TYPE:
            return []
        if not str(asset.id).upper().startswith(INVERTER_STATION_ASSET_ID_PREFIX):
            return []
        if zone_id is not None and asset.zone_id != zone_id:
            return []
        return [asset.id]

    return sorted(
        a.id
        for a in assets.list(
            utility_kind=RENEWABLES_UTILITY_KIND,
            zone_id=zone_id,
            asset_type=INVERTER_STATION_ASSET_TYPE,
        )
        if str(a.id).upper().startswith(INVERTER_STATION_ASSET_ID_PREFIX)
    )


def load_inverter_asset_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    """Persisted inverter attributes + profile nominals for PdM panels."""
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != RENEWABLES_UTILITY_KIND:
        return None
    if asset.type != INVERTER_STATION_ASSET_TYPE:
        return None
    if not str(asset.id).upper().startswith(INVERTER_STATION_ASSET_ID_PREFIX):
        return None
    profile = dict(asset.profile or {}) if isinstance(asset.profile, dict) else {}
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone_id": asset.zone_id,
        "utility_kind": asset.utility_kind,
        "asset_type": asset.type,
        "criticality": asset.criticality or "high",
        "nominal_active_power_kw": profile.get("nominal_active_power_kw"),
        "nominal_inverter_efficiency_pct": profile.get(
            "nominal_inverter_efficiency_pct"
        ),
    }


def load_inverter_telemetry(
    db: Session,
    *,
    asset_id: str | None = None,
    zone_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Fetch chronological inverter PdM metrics from PostgreSQL.

    Always constrains ``utility_kind="renewables"`` and INV asset IDs only.
    Never loads SOL/WT generation assets into the PdM pool.
    """
    start, end = ensure_utc_bounds(start, end)
    asset_ids = resolve_inverter_asset_ids(db, zone_id=zone_id, asset_id=asset_id)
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
                utility_kind=RENEWABLES_UTILITY_KIND,
                start=start,
                end=end,
                limit=per_asset,
            )
        )
    return asset_ids, rows


__all__ = [
    "load_generation_asset_context",
    "load_generation_telemetry",
    "load_inverter_asset_context",
    "load_inverter_telemetry",
    "resolve_generation_asset_ids",
    "resolve_inverter_asset_ids",
]
