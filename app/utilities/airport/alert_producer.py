"""
Airport → Alert producer (U3.5).

Translates Airport evaluate_alerts() codes into persisted Alerts via
AlertService. Set-diff sync prevents per-tick spam; clearing a code resolves
the open alert.

Severity mapping (matches existing Alert severity vocabulary):
- ``*_elevated`` / ``*_rising`` / ``*_falling`` → medium
- ``*_high`` → high
- ``*_critical`` / discrete offline → critical

``unavailable`` is a condition vocabulary label — not an alert_code.
POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.domain.enums import AlertScope, AlertSource
from app.domain.models import Asset
from app.services.alert_service import AlertService

_AIRPORT_CODE_META: dict[str, tuple[str, str, str]] = {
    "lighting_offline": (
        "Airport airfield lighting offline",
        "Rule-based assessment: lighting_ok indicates airfield lighting path down "
        "(POC — not airside / ICAO certified).",
        "critical",
    ),
    "fuel_system_offline": (
        "Airport fuel system offline",
        "Rule-based assessment: fuel_system_ok indicates fuel path down "
        "(POC — not fuel-QA certified).",
        "critical",
    ),
    "pump_offline": (
        "Airport apron drainage pump offline",
        "Rule-based assessment: pump_online indicates drainage pump path down (POC).",
        "critical",
    ),
    "power_draw_elevated": (
        "Airport power draw elevated",
        "Rule-based assessment: power_draw_kw deviation vs nominal above warning band (POC).",
        "medium",
    ),
    "power_draw_high": (
        "Airport power draw high",
        "Rule-based assessment: power_draw_kw deviation vs nominal above high band (POC).",
        "high",
    ),
    "power_draw_critical": (
        "Airport power draw critical",
        "Rule-based assessment: power_draw_kw deviation vs nominal at critical band (POC).",
        "critical",
    ),
    "fuel_level_elevated": (
        "Airport fuel level shortfall elevated",
        "Rule-based assessment: fuel_level_pct shortfall vs nominal above warning band (POC).",
        "medium",
    ),
    "fuel_level_high": (
        "Airport fuel level shortfall high",
        "Rule-based assessment: fuel_level_pct shortfall vs nominal above high band (POC).",
        "high",
    ),
    "fuel_level_critical": (
        "Airport fuel level collapse",
        "Rule-based assessment: fuel_level_pct shortfall vs nominal at critical band (POC).",
        "critical",
    ),
    "fuel_level_falling": (
        "Airport fuel level falling",
        "Rule-based assessment: fuel_level_pct falling while shortfall elevated (POC).",
        "medium",
    ),
    "space_temp_elevated": (
        "Airport space temperature elevated",
        "Rule-based assessment: space_temp_c above warning band (POC).",
        "medium",
    ),
    "space_temp_high": (
        "Airport space temperature high",
        "Rule-based assessment: space_temp_c above high band (POC).",
        "high",
    ),
    "space_temp_critical": (
        "Airport space temperature critical",
        "Rule-based assessment: space_temp_c at critical band (POC).",
        "critical",
    ),
    "space_temp_rising": (
        "Airport space temperature rising",
        "Rule-based assessment: space_temp_c rising while elevated (POC).",
        "medium",
    ),
    "hvac_load_elevated": (
        "Airport HVAC load elevated",
        "Rule-based assessment: hvac_load_pct overshoot vs nominal above warning band (POC).",
        "medium",
    ),
    "hvac_load_high": (
        "Airport HVAC load high",
        "Rule-based assessment: hvac_load_pct overshoot vs nominal above high band (POC).",
        "high",
    ),
    "hvac_load_critical": (
        "Airport HVAC overload critical",
        "Rule-based assessment: hvac_load_pct overshoot vs nominal at critical band (POC).",
        "critical",
    ),
    "hvac_load_rising": (
        "Airport HVAC load rising",
        "Rule-based assessment: hvac_load_pct rising while elevated (POC).",
        "medium",
    ),
    "drainage_level_elevated": (
        "Airport drainage level elevated",
        "Rule-based assessment: drainage_level_pct overshoot vs nominal above warning band (POC).",
        "medium",
    ),
    "drainage_level_high": (
        "Airport drainage level high",
        "Rule-based assessment: drainage_level_pct overshoot vs nominal above high band (POC).",
        "high",
    ),
    "drainage_level_critical": (
        "Airport drainage flood stress critical",
        "Rule-based assessment: drainage_level_pct overshoot vs nominal at critical band (POC).",
        "critical",
    ),
    "drainage_level_rising": (
        "Airport drainage level rising",
        "Rule-based assessment: drainage_level_pct rising while elevated (POC).",
        "medium",
    ),
}


def airport_alert_meta(code: str) -> tuple[str, str | None, str]:
    if code in _AIRPORT_CODE_META:
        title, description, severity = _AIRPORT_CODE_META[code]
        return title, description, severity
    return code.replace("_", " ").title(), f"Airport condition code: {code}", "medium"


def known_airport_alert_codes() -> frozenset[str]:
    return frozenset(_AIRPORT_CODE_META.keys())


def sync_airport_asset_alerts(db: Session, *, asset: Asset, codes: list[str]) -> None:
    """
    Set-diff sync for one Airport asset after condition evaluation.

    Only maps known Airport finding codes; ignores unknown codes
    (including the condition label ``unavailable``).
    """
    present = {c for c in codes if c in _AIRPORT_CODE_META}
    AlertService(db).sync_condition_set(
        source=AlertSource.TELEMETRY.value,
        utility_kind=asset.utility_kind,
        scope=AlertScope.ASSET.value,
        zone_id=asset.zone_id,
        asset_id=asset.id,
        present_codes=present,
        meta_for_code=airport_alert_meta,
        resolve_notes="Airport threshold condition cleared",
    )
