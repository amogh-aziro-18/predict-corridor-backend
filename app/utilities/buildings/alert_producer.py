"""
Buildings → Alert producer (U1.5).

Translates Buildings evaluate_alerts() codes into persisted Alerts via
AlertService. Set-diff sync prevents per-tick spam; clearing a code resolves
the open alert.

Severity mapping (matches existing Alert severity vocabulary):
- ``*_elevated`` / ``*_rising`` → medium
- ``*_high`` → high
- ``*_critical`` / ``fire_panel_fault`` / ``service_down`` → critical

``unavailable`` is a condition vocabulary label — not an alert_code.
POC ASSUMPTION — NOT BMS / LIFE-SAFETY CERTIFIED.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.domain.enums import AlertScope, AlertSource
from app.domain.models import Asset
from app.services.alert_service import AlertService

_BUILDINGS_CODE_META: dict[str, tuple[str, str, str]] = {
    "fire_panel_fault": (
        "Buildings fire panel fault",
        "Rule-based assessment: fire_panel_ok indicates fault/alarm (POC — not life-safety certified).",
        "critical",
    ),
    "service_down": (
        "Buildings service unavailable",
        "Rule-based assessment: service_up indicates building service down (POC — not BMS certified).",
        "critical",
    ),
    "space_temp_elevated": (
        "Buildings space temperature elevated",
        "Rule-based assessment: space temperature above warning band (POC — not comfort standard).",
        "medium",
    ),
    "space_temp_high": (
        "Buildings space temperature high",
        "Rule-based assessment: space temperature above high band (POC — not comfort standard).",
        "high",
    ),
    "space_temp_critical": (
        "Buildings space temperature critical",
        "Rule-based assessment: space temperature at or above critical band (POC — not comfort standard).",
        "critical",
    ),
    "space_temp_rising": (
        "Buildings space temperature rising",
        "Rule-based assessment: space temperature rising while elevated (POC).",
        "medium",
    ),
    "hvac_load_elevated": (
        "Buildings HVAC load elevated",
        "Rule-based assessment: HVAC load above warning band (POC — not plant design standard).",
        "medium",
    ),
    "hvac_load_high": (
        "Buildings HVAC load high",
        "Rule-based assessment: HVAC load above high band (POC — not plant design standard).",
        "high",
    ),
    "hvac_load_critical": (
        "Buildings HVAC load critical",
        "Rule-based assessment: HVAC load at or above critical band (POC — not plant design standard).",
        "critical",
    ),
    "hvac_load_rising": (
        "Buildings HVAC load rising",
        "Rule-based assessment: HVAC load rising while elevated (POC).",
        "medium",
    ),
    "power_draw_elevated": (
        "Buildings power draw elevated",
        "Rule-based assessment: power draw deviation from nominal above warning band (POC).",
        "medium",
    ),
    "power_draw_high": (
        "Buildings power draw high",
        "Rule-based assessment: power draw deviation from nominal above high band (POC).",
        "high",
    ),
    "power_draw_critical": (
        "Buildings power draw critical",
        "Rule-based assessment: power draw deviation from nominal at critical band (POC).",
        "critical",
    ),
}


def buildings_alert_meta(code: str) -> tuple[str, str | None, str]:
    if code in _BUILDINGS_CODE_META:
        title, description, severity = _BUILDINGS_CODE_META[code]
        return title, description, severity
    return code.replace("_", " ").title(), f"Buildings condition code: {code}", "medium"


def known_buildings_alert_codes() -> frozenset[str]:
    return frozenset(_BUILDINGS_CODE_META.keys())


def sync_buildings_asset_alerts(db: Session, *, asset: Asset, codes: list[str]) -> None:
    """
    Set-diff sync for one Buildings asset after condition evaluation.

    Only maps known Buildings finding codes; ignores unknown codes
    (including the condition label ``unavailable``).
    """
    present = {c for c in codes if c in _BUILDINGS_CODE_META}
    AlertService(db).sync_condition_set(
        source=AlertSource.TELEMETRY.value,
        utility_kind=asset.utility_kind,
        scope=AlertScope.ASSET.value,
        zone_id=asset.zone_id,
        asset_id=asset.id,
        present_codes=present,
        meta_for_code=buildings_alert_meta,
        resolve_notes="Buildings threshold condition cleared",
    )
