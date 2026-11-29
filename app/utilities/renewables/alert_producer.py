"""
Renewables → Alert producer (U2.5).

Translates Renewables evaluate_alerts() codes into persisted Alerts via
AlertService. Set-diff sync prevents per-tick spam; clearing a code resolves
the open alert.

Severity mapping (matches existing Alert severity vocabulary):
- ``*_elevated`` / ``*_falling`` → medium
- ``*_high`` / resource elevated → high
- ``*_critical`` / ``inverter_offline`` / extreme resource → critical

``unavailable`` is a condition vocabulary label — not an alert_code.
POC ASSUMPTION — NOT GRID-CODE / PLANT CERTIFIED.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.domain.enums import AlertScope, AlertSource
from app.domain.models import Asset
from app.services.alert_service import AlertService

_RENEWABLES_CODE_META: dict[str, tuple[str, str, str]] = {
    "inverter_offline": (
        "Renewables inverter offline",
        "Rule-based assessment: inverter_online indicates station path down "
        "(POC — not grid-code / plant certified).",
        "critical",
    ),
    "active_power_elevated": (
        "Renewables active power shortfall elevated",
        "Rule-based assessment: active power shortfall vs nominal above warning band "
        "(POC — generation under-production, not Buildings-style overdraw).",
        "medium",
    ),
    "active_power_high": (
        "Renewables active power shortfall high",
        "Rule-based assessment: active power shortfall vs nominal above high band (POC).",
        "high",
    ),
    "active_power_critical": (
        "Renewables active power shortfall critical",
        "Rule-based assessment: active power shortfall vs nominal at critical band (POC).",
        "critical",
    ),
    "active_power_falling": (
        "Renewables active power falling",
        "Rule-based assessment: active power falling while shortfall elevated (POC).",
        "medium",
    ),
    "inverter_efficiency_elevated": (
        "Renewables inverter efficiency below nominal",
        "Rule-based assessment: inverter efficiency shortfall above warning band (POC).",
        "medium",
    ),
    "inverter_efficiency_high": (
        "Renewables inverter efficiency shortfall high",
        "Rule-based assessment: inverter efficiency shortfall above high band (POC).",
        "high",
    ),
    "inverter_efficiency_critical": (
        "Renewables inverter efficiency collapse",
        "Rule-based assessment: inverter efficiency shortfall at critical band (POC).",
        "critical",
    ),
    "inverter_efficiency_falling": (
        "Renewables inverter efficiency falling",
        "Rule-based assessment: inverter efficiency falling while below nominal (POC).",
        "medium",
    ),
    "solar_irradiance_low": (
        "Renewables low solar irradiance (stressed output)",
        "Rule-based assessment: low irradiance with stressed active power (POC resource band).",
        "medium",
    ),
    "solar_irradiance_critical_resource": (
        "Renewables very low solar irradiance (stressed output)",
        "Rule-based assessment: very low irradiance with stressed active power (POC).",
        "high",
    ),
    "wind_speed_elevated": (
        "Renewables elevated wind with stressed output",
        "Rule-based assessment: elevated wind with stressed active power (POC resource band).",
        "medium",
    ),
    "wind_speed_extreme": (
        "Renewables extreme wind with stressed output",
        "Rule-based assessment: extreme wind resource with stressed active power (POC).",
        "high",
    ),
}


def renewables_alert_meta(code: str) -> tuple[str, str | None, str]:
    if code in _RENEWABLES_CODE_META:
        title, description, severity = _RENEWABLES_CODE_META[code]
        return title, description, severity
    return code.replace("_", " ").title(), f"Renewables condition code: {code}", "medium"


def known_renewables_alert_codes() -> frozenset[str]:
    return frozenset(_RENEWABLES_CODE_META.keys())


def sync_renewables_asset_alerts(db: Session, *, asset: Asset, codes: list[str]) -> None:
    """
    Set-diff sync for one Renewables asset after condition evaluation.

    Only maps known Renewables finding codes; ignores unknown codes
    (including the condition label ``unavailable``).
    """
    present = {c for c in codes if c in _RENEWABLES_CODE_META}
    AlertService(db).sync_condition_set(
        source=AlertSource.TELEMETRY.value,
        utility_kind=asset.utility_kind,
        scope=AlertScope.ASSET.value,
        zone_id=asset.zone_id,
        asset_id=asset.id,
        present_codes=present,
        meta_for_code=renewables_alert_meta,
        resolve_notes="Renewables threshold condition cleared",
    )
