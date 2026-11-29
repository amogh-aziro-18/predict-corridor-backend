"""
Road → Alert producer (Phase R3).

Translates Road evaluate_alerts() codes into persisted Alerts via
AlertService. Set-diff sync prevents per-tick spam; clearing a code resolves
the open alert.

Severity mapping (matches existing Alert severity vocabulary):
- ``*_elevated`` → medium
- ``*_high`` → high
- ``*_critical`` → critical

``unavailable`` is a condition vocabulary label — not an alert_code.
``traffic_volume_vph`` never produces finding codes.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.domain.enums import AlertScope, AlertSource
from app.domain.models import Asset
from app.services.alert_service import AlertService

_ROAD_CODE_META: dict[str, tuple[str, str, str]] = {
    "congestion_elevated": (
        "Road congestion elevated",
        "Rule-based assessment: congestion index above warning band (POC).",
        "medium",
    ),
    "congestion_high": (
        "Road congestion high",
        "Rule-based assessment: congestion index above high band (POC).",
        "high",
    ),
    "congestion_critical": (
        "Road congestion critical",
        "Rule-based assessment: congestion index at or above critical band (POC).",
        "critical",
    ),
    "avg_speed_elevated": (
        "Road average speed low",
        "Rule-based assessment: average speed at or below warning band (POC).",
        "medium",
    ),
    "avg_speed_high": (
        "Road average speed very low",
        "Rule-based assessment: average speed at or below high band (POC).",
        "high",
    ),
    "avg_speed_critical": (
        "Road average speed critically low",
        "Rule-based assessment: average speed at or below critical band (POC).",
        "critical",
    ),
    "surface_condition_elevated": (
        "Road surface condition degraded",
        "Rule-based assessment: surface condition index at or below warning band (POC).",
        "medium",
    ),
    "surface_condition_high": (
        "Road surface condition poor",
        "Rule-based assessment: surface condition index at or below high band (POC).",
        "high",
    ),
    "surface_condition_critical": (
        "Road surface condition critical",
        "Rule-based assessment: surface condition index at or below critical band (POC).",
        "critical",
    ),
    "lane_availability_elevated": (
        "Road lane availability reduced",
        "Rule-based assessment: lane availability at or below warning band (POC).",
        "medium",
    ),
    "lane_availability_high": (
        "Road lane availability low",
        "Rule-based assessment: lane availability at or below high band (POC).",
        "high",
    ),
    "lane_availability_critical": (
        "Road lane availability critical",
        "Rule-based assessment: lane availability at or below critical band (POC).",
        "critical",
    ),
}


def road_alert_meta(code: str) -> tuple[str, str | None, str]:
    if code in _ROAD_CODE_META:
        title, description, severity = _ROAD_CODE_META[code]
        return title, description, severity
    return code.replace("_", " ").title(), f"Road condition code: {code}", "medium"


def known_road_alert_codes() -> frozenset[str]:
    return frozenset(_ROAD_CODE_META.keys())


def sync_road_asset_alerts(db: Session, *, asset: Asset, codes: list[str]) -> None:
    """
    Set-diff sync for one Road asset after condition evaluation.

    Only maps known Road finding codes; ignores unknown codes
    (including the condition label ``unavailable``).
    """
    present = {c for c in codes if c in _ROAD_CODE_META}
    AlertService(db).sync_condition_set(
        source=AlertSource.TELEMETRY.value,
        utility_kind=asset.utility_kind,
        scope=AlertScope.ASSET.value,
        zone_id=asset.zone_id,
        asset_id=asset.id,
        present_codes=present,
        meta_for_code=road_alert_meta,
        resolve_notes="Road threshold condition cleared",
    )
