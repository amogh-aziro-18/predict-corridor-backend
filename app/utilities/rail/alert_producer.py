"""
Rail → Alert producer (U4.5).

Translates Rail evaluate_alerts() codes into persisted Alerts via
AlertService. Set-diff sync prevents per-tick spam; clearing a code resolves
the open alert.

Severity mapping (matches existing Alert severity vocabulary):
- ``*_elevated`` / ``*_rising`` / ``*_falling`` → medium
- ``*_high`` → high
- ``*_critical`` / discrete offline → critical

``unavailable`` is a condition vocabulary label — not an alert_code.
POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.domain.enums import AlertScope, AlertSource
from app.domain.models import Asset
from app.services.alert_service import AlertService

_RAIL_CODE_META: dict[str, tuple[str, str, str]] = {
    "signal_offline": (
        "Rail signal path offline",
        "Rule-based assessment: signal_ok indicates signalling path down "
        "(POC — not CENELEC / EN 50126 certified).",
        "critical",
    ),
    "interlocking_offline": (
        "Rail interlocking path offline",
        "Rule-based assessment: interlocking_ok indicates interlocking path down "
        "(POC — not CENELEC / EN 50126 certified).",
        "critical",
    ),
    "substation_offline": (
        "Rail traction substation offline",
        "Rule-based assessment: substation_online indicates traction path down "
        "(POC — not CENELEC / EN 50126 certified).",
        "critical",
    ),
    "power_draw_elevated": (
        "Rail power draw elevated",
        "Rule-based assessment: power_draw_kw deviation vs nominal above warning band (POC).",
        "medium",
    ),
    "power_draw_high": (
        "Rail power draw high",
        "Rule-based assessment: power_draw_kw deviation vs nominal above high band (POC).",
        "high",
    ),
    "power_draw_critical": (
        "Rail power draw critical",
        "Rule-based assessment: power_draw_kw deviation vs nominal at critical band (POC).",
        "critical",
    ),
    "traction_load_elevated": (
        "Rail traction load elevated",
        "Rule-based assessment: traction_load_pct overshoot vs nominal above warning band (POC).",
        "medium",
    ),
    "traction_load_high": (
        "Rail traction load high",
        "Rule-based assessment: traction_load_pct overshoot vs nominal above high band (POC).",
        "high",
    ),
    "traction_load_critical": (
        "Rail traction overload critical",
        "Rule-based assessment: traction_load_pct overshoot vs nominal at critical band (POC).",
        "critical",
    ),
    "traction_load_rising": (
        "Rail traction load rising",
        "Rule-based assessment: traction_load_pct rising while elevated (POC).",
        "medium",
    ),
    "voltage_elevated": (
        "Rail voltage deviation elevated",
        "Rule-based assessment: voltage_kv deviation vs nominal above warning band (POC).",
        "medium",
    ),
    "voltage_high": (
        "Rail voltage deviation high",
        "Rule-based assessment: voltage_kv deviation vs nominal above high band (POC).",
        "high",
    ),
    "voltage_critical": (
        "Rail voltage collapse/swell critical",
        "Rule-based assessment: voltage_kv deviation vs nominal at critical band (POC).",
        "critical",
    ),
    "voltage_falling": (
        "Rail voltage falling",
        "Rule-based assessment: voltage_kv falling while deviation elevated (POC).",
        "medium",
    ),
    "siding_occupancy_elevated": (
        "Rail siding occupancy elevated",
        "Rule-based assessment: siding_occupancy_pct overshoot vs nominal above warning band (POC).",
        "medium",
    ),
    "siding_occupancy_high": (
        "Rail siding occupancy high",
        "Rule-based assessment: siding_occupancy_pct overshoot vs nominal above high band (POC).",
        "high",
    ),
    "siding_occupancy_critical": (
        "Rail siding occupancy flood critical",
        "Rule-based assessment: siding_occupancy_pct overshoot vs nominal at critical band (POC).",
        "critical",
    ),
    "siding_occupancy_rising": (
        "Rail siding occupancy rising",
        "Rule-based assessment: siding_occupancy_pct rising while elevated (POC).",
        "medium",
    ),
}


def rail_alert_meta(code: str) -> tuple[str, str | None, str]:
    if code in _RAIL_CODE_META:
        title, description, severity = _RAIL_CODE_META[code]
        return title, description, severity
    return code.replace("_", " ").title(), f"Rail condition code: {code}", "medium"


def known_rail_alert_codes() -> frozenset[str]:
    return frozenset(_RAIL_CODE_META.keys())


def sync_rail_asset_alerts(db: Session, *, asset: Asset, codes: list[str]) -> None:
    """
    Set-diff sync for one Rail asset after condition evaluation.

    Only maps known Rail finding codes; ignores unknown codes
    (including the condition label ``unavailable``).
    """
    present = {c for c in codes if c in _RAIL_CODE_META}
    AlertService(db).sync_condition_set(
        source=AlertSource.TELEMETRY.value,
        utility_kind=asset.utility_kind,
        scope=AlertScope.ASSET.value,
        zone_id=asset.zone_id,
        asset_id=asset.id,
        present_codes=present,
        meta_for_code=rail_alert_meta,
        resolve_notes="Rail threshold condition cleared",
    )
