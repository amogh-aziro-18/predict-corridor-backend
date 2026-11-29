"""
Parameter what-if rules (Phase 14.14 + Gas + Communications + Road + Buildings +
Renewables + Airport + Rail).

Transparent, explainable operational projections using existing Water/Power/Gas/
Communications/Road/Buildings/Renewables/Airport/Rail threshold bands. Not a physics
solver. Not random. Not a traffic microsimulation, BMS, plant, grid-code,
airside / ICAO, traction-power-flow, interlocking, or CENELEC model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.utilities.airport import health as airport_health
from app.utilities.airport.metrics import ASSET_TYPE_METRICS as AIRPORT_ASSET_TYPE_METRICS
from app.utilities.buildings import health as buildings_health
from app.utilities.buildings.metrics import ASSET_TYPE_METRICS as BUILDINGS_ASSET_TYPE_METRICS
from app.utilities.communications import health as communications_health
from app.utilities.gas import health as gas_health
from app.utilities.power import health as power_health
from app.utilities.rail import health as rail_health
from app.utilities.rail.metrics import ASSET_TYPE_METRICS as RAIL_ASSET_TYPE_METRICS
from app.utilities.renewables import health as renewables_health
from app.utilities.renewables.metrics import ASSET_TYPE_METRICS as RENEWABLES_ASSET_TYPE_METRICS
from app.utilities.road import health as road_health
from app.utilities.water import health as water_health

# Supported parameter keys by utility (only if baseline telemetry exists).
POWER_PARAMETERS = ("load_pct", "voltage_kv", "oil_temp_c")
WATER_PARAMETERS = ("pressure", "tank_level", "reservoir_level", "flow_rate", "pump_speed")
GAS_PARAMETERS = (
    "compressor_load_pct",
    "vibration_mm_s",
    "temperature_c",
    "leak_indicator",
    "gas_quality_pct",
    "pressure_bar",
    "flow_rate_nm3_h",
    "valve_position_pct",
)
COMMUNICATIONS_PARAMETERS = (
    "link_rtt_ms",
    "packet_loss_pct",
    "link_up",
    "cabinet_temp_c",
    "power_draw_w",
)
# traffic_volume_vph is intentionally excluded — contextual only in Road health.
ROAD_PARAMETERS = (
    "congestion_index",
    "avg_speed_kmh",
    "surface_condition_index",
    "lane_availability",
)
# Locked Buildings twin catalog (U1.9) — availability = live baseline ∩ type subset.
BUILDINGS_PARAMETERS = (
    "space_temp_c",
    "hvac_load_pct",
    "power_draw_kw",
    "fire_panel_ok",
    "service_up",
)
# Locked Renewables twin catalog (U2.9) — availability = live baseline ∩ type subset.
RENEWABLES_PARAMETERS = (
    "active_power_kw",
    "energy_today_kwh",
    "solar_irradiance_wm2",
    "wind_speed_ms",
    "inverter_efficiency_pct",
    "inverter_online",
)
# Locked Airport twin catalog (U3.9) — availability = live baseline ∩ type subset.
AIRPORT_PARAMETERS = (
    "power_draw_kw",
    "lighting_ok",
    "fuel_level_pct",
    "fuel_system_ok",
    "space_temp_c",
    "hvac_load_pct",
    "drainage_level_pct",
    "pump_online",
)
# Locked Rail twin catalog (U4.9) — availability = live baseline ∩ type subset.
RAIL_PARAMETERS = (
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
    "traction_load_pct",
    "voltage_kv",
    "substation_online",
    "siding_occupancy_pct",
)

# Relative-band metrics → Asset.profile nominal field (same as live health).
GAS_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "pressure_bar": "nominal_pressure_bar",
    "flow_rate_nm3_h": "nominal_flow_nm3_h",
}
COMMUNICATIONS_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "link_rtt_ms": "nominal_link_rtt_ms",
    "power_draw_w": "nominal_power_draw_w",
}
BUILDINGS_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "power_draw_kw": "nominal_power_draw_kw",
}
RENEWABLES_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "active_power_kw": "nominal_active_power_kw",
    "inverter_efficiency_pct": "nominal_inverter_efficiency_pct",
}
AIRPORT_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "power_draw_kw": "nominal_power_draw_kw",
    "fuel_level_pct": "nominal_fuel_level_pct",
    "hvac_load_pct": "nominal_hvac_load_pct",
    "drainage_level_pct": "nominal_drainage_level_pct",
}
RAIL_NOMINAL_PROFILE_KEYS: dict[str, str] = {
    "power_draw_kw": "nominal_power_draw_kw",
    "traction_load_pct": "nominal_traction_load_pct",
    "voltage_kv": "nominal_voltage_kv",
    "siding_occupancy_pct": "nominal_siding_occupancy_pct",
}

_PARAMETER_CATALOGS: dict[str, tuple[str, ...]] = {
    "power": POWER_PARAMETERS,
    "water": WATER_PARAMETERS,
    "gas": GAS_PARAMETERS,
    "communications": COMMUNICATIONS_PARAMETERS,
    "road": ROAD_PARAMETERS,
    "buildings": BUILDINGS_PARAMETERS,
    "renewables": RENEWABLES_PARAMETERS,
    "airport": AIRPORT_PARAMETERS,
    "rail": RAIL_PARAMETERS,
}

# Live condition vocabulary used by Communications and Road health modules.
_LIVE_CONDITION_RISK = {
    "healthy": "low",
    "warning": "medium",
    "high_risk": "high",
    "critical": "critical",
    "unavailable": "critical",
}

# Backward-compatible alias (Communications tests / callers).
_COMM_CONDITION_RISK = _LIVE_CONDITION_RISK


@dataclass(frozen=True)
class ParameterProjection:
    available: bool
    parameter: str
    baseline_value: float | None
    projected_value: float | None
    unit: str
    condition: str  # HEALTHY | STABLE | AT RISK | CRITICAL | UNAVAILABLE
    potential_alert: bool
    potential_risk: str
    explanation: str
    recommended_action: str
    rule_refs: list[str]


def list_supported_parameters(utility_kind: str, available_metrics: set[str]) -> list[dict[str, Any]]:
    kind = (utility_kind or "").lower()
    catalog = _PARAMETER_CATALOGS.get(kind, ())
    out: list[dict[str, Any]] = []
    for key in catalog:
        out.append(
            {
                "parameter": key,
                "available": key in available_metrics,
                "unit": _unit_for(key),
                "note": (
                    "Live baseline present — parameter what-if supported."
                    if key in available_metrics
                    else "Scenario unavailable for this parameter (no live baseline telemetry)."
                ),
            }
        )
    return out


def nominal_from_profile(parameter: str, profile: dict[str, Any] | None) -> float | None:
    """Resolve Gas/Communications/Buildings/Renewables/Airport/Rail profile nominal for relative bands."""
    if not profile:
        return None
    key = (
        GAS_NOMINAL_PROFILE_KEYS.get(parameter)
        or COMMUNICATIONS_NOMINAL_PROFILE_KEYS.get(parameter)
        or BUILDINGS_NOMINAL_PROFILE_KEYS.get(parameter)
        or RENEWABLES_NOMINAL_PROFILE_KEYS.get(parameter)
        or AIRPORT_NOMINAL_PROFILE_KEYS.get(parameter)
        or RAIL_NOMINAL_PROFILE_KEYS.get(parameter)
    )
    if not key:
        return None
    raw = profile.get(key)
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if abs(value) < 1e-9:
        return None
    return value


def project_parameter(
    *,
    utility_kind: str,
    asset_type: str,
    parameter: str,
    baseline_value: float | None,
    delta_percent: float | None,
    absolute_value: float | None,
    nominal_value: float | None = None,
) -> ParameterProjection:
    kind = (utility_kind or "").lower()
    param = (parameter or "").strip()

    if kind == "power" and param not in POWER_PARAMETERS:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Power).")
    if kind == "water" and param not in WATER_PARAMETERS:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Water).")
    if kind == "gas" and param not in GAS_PARAMETERS:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Gas).")
    if kind == "communications" and param not in COMMUNICATIONS_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Communications).",
        )
    if kind == "road" and param not in ROAD_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Road).",
        )
    if kind == "buildings" and param not in BUILDINGS_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Buildings).",
        )
    if kind == "renewables" and param not in RENEWABLES_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Renewables).",
        )
    if kind == "airport" and param not in AIRPORT_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Airport).",
        )
    if kind == "rail" and param not in RAIL_PARAMETERS:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (not supported for Rail).",
        )
    if kind not in {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
        "rail",
    }:
        return _unavailable(param, "Scenario unavailable for this utility.")

    if baseline_value is None:
        return _unavailable(
            param,
            "Scenario unavailable for this parameter (no live baseline telemetry).",
        )

    if absolute_value is not None:
        projected = float(absolute_value)
        change_note = f"absolute value set to {projected}"
    elif delta_percent is not None:
        # Framework convention: X_projected = X_baseline × (1 + delta_percent / 100)
        projected = float(baseline_value) * (1.0 + float(delta_percent) / 100.0)
        change_note = f"changed by {delta_percent:+.1f}%"
    else:
        return _unavailable(param, "Provide delta_percent or absolute_value.")

    projected = round(projected, 2)
    baseline = round(float(baseline_value), 2)

    if kind == "power":
        return _project_power(param, baseline, projected, change_note, asset_type)
    if kind == "gas":
        return _project_gas(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    if kind == "communications":
        return _project_communications(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    if kind == "road":
        return _project_road(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
        )
    if kind == "buildings":
        return _project_buildings(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    if kind == "renewables":
        return _project_renewables(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    if kind == "airport":
        return _project_airport(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    if kind == "rail":
        return _project_rail(
            param,
            baseline,
            projected,
            change_note,
            asset_type=asset_type,
            nominal_value=nominal_value,
        )
    return _project_water(param, baseline, projected, change_note)


def _project_power(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    asset_type: str,
) -> ParameterProjection:
    unit = _unit_for(param)
    condition = "HEALTHY"
    potential_alert = False
    risk = "low"
    refs: list[str] = []
    action = "Continue normal monitoring."

    if param == "load_pct":
        refs = [
            f"LOAD_WARN={power_health.LOAD_WARN}",
            f"LOAD_HIGH={power_health.LOAD_HIGH}",
            f"LOAD_CRITICAL={power_health.LOAD_CRITICAL}",
        ]
        if projected >= power_health.LOAD_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Reduce load or shed non-critical demand; inspect transformer thermal margin."
        elif projected >= power_health.LOAD_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Prepare load relief; verify cooling and oil temperature trends."
        elif projected >= power_health.LOAD_WARN:
            condition, potential_alert, risk = "STABLE", False, "medium"
            action = "Increase monitoring cadence on load and oil temperature."
        explanation = (
            f"Load {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Compared to Power health bands warn≥{power_health.LOAD_WARN}, "
            f"high≥{power_health.LOAD_HIGH}, critical≥{power_health.LOAD_CRITICAL}."
        )
    elif param == "oil_temp_c":
        refs = [
            f"OIL_WARN={power_health.OIL_WARN}",
            f"OIL_HIGH={power_health.OIL_HIGH}",
            f"OIL_CRITICAL={power_health.OIL_CRITICAL}",
        ]
        if projected >= power_health.OIL_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Urgent thermal inspection; reduce load and verify cooling."
        elif projected >= power_health.OIL_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Investigate cooling path; consider load reduction."
        elif projected >= power_health.OIL_WARN:
            condition, potential_alert, risk = "STABLE", False, "medium"
            action = "Monitor oil temperature trend closely."
        explanation = (
            f"Oil temperature {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Bands warn≥{power_health.OIL_WARN}, high≥{power_health.OIL_HIGH}, "
            f"critical≥{power_health.OIL_CRITICAL} (°C)."
        )
    else:  # voltage_kv
        refs = [
            f"HV_VOLTAGE_LOW={power_health.HV_VOLTAGE_LOW}",
            f"HV_VOLTAGE_CRITICAL={power_health.HV_VOLTAGE_CRITICAL}",
            f"MV_VOLTAGE_LOW={power_health.MV_VOLTAGE_LOW}",
            f"MV_VOLTAGE_CRITICAL={power_health.MV_VOLTAGE_CRITICAL}",
        ]
        hv = projected >= 50.0 or baseline >= 50.0
        low = power_health.HV_VOLTAGE_LOW if hv else power_health.MV_VOLTAGE_LOW
        crit = power_health.HV_VOLTAGE_CRITICAL if hv else power_health.MV_VOLTAGE_CRITICAL
        if projected <= crit:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Investigate undervoltage; check feeder and transformer taps."
        elif projected <= low:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Verify voltage regulation and downstream loading."
        explanation = (
            f"Voltage {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Using {'HV' if hv else 'MV'} bands low≤{low}, critical≤{crit} "
            f"(asset_type={asset_type or 'n/a'})."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _project_water(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
) -> ParameterProjection:
    unit = _unit_for(param)
    condition = "HEALTHY"
    potential_alert = False
    risk = "low"
    refs: list[str] = []
    action = "Continue normal monitoring."

    if param == "pressure":
        refs = [
            f"PRESSURE_CRITICAL_LOW={water_health.PRESSURE_CRITICAL_LOW}",
            f"PRESSURE_LOW={water_health.PRESSURE_LOW}",
            f"PRESSURE_HIGH={water_health.PRESSURE_HIGH}",
        ]
        if projected <= water_health.PRESSURE_CRITICAL_LOW:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Investigate pressure collapse; check pumps and isolation valves."
        elif projected < water_health.PRESSURE_LOW or projected > water_health.PRESSURE_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Verify pump duty and network demand; inspect for leaks if low."
        elif projected < water_health.PRESSURE_IDEAL[0] or projected > water_health.PRESSURE_IDEAL[1]:
            condition, risk = "STABLE", "medium"
            action = "Tune toward ideal pressure band."
        explanation = (
            f"Pressure {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Critical low≤{water_health.PRESSURE_CRITICAL_LOW}, "
            f"low<{water_health.PRESSURE_LOW}, high>{water_health.PRESSURE_HIGH}."
        )
    elif param in {"tank_level", "reservoir_level"}:
        refs = [
            f"LEVEL_CRITICAL={water_health.LEVEL_CRITICAL}",
            f"LEVEL_LOW={water_health.LEVEL_LOW}",
        ]
        if projected <= water_health.LEVEL_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Increase inflow / curtail demand; protect critical zones."
        elif projected < water_health.LEVEL_LOW:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Raise storage; review outflow schedule."
        explanation = (
            f"Level {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Critical≤{water_health.LEVEL_CRITICAL}, low<{water_health.LEVEL_LOW}."
        )
    elif param == "flow_rate":
        refs = [f"FLOW_LOW={water_health.FLOW_LOW}"]
        if projected < water_health.FLOW_LOW:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Check pump availability and network restrictions."
        elif projected > baseline * 1.35:
            condition, risk = "STABLE", "medium"
            action = "Validate demand surge vs pump capacity."
        explanation = (
            f"Flow {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Low-flow band <{water_health.FLOW_LOW}."
        )
    else:  # pump_speed
        refs = ["pump_speed operational heuristic (not a physics model)"]
        if projected <= 50:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Investigate pump duty cycle and standby capacity."
        explanation = (
            f"Pump speed {baseline}{unit} → {projected}{unit} ({change_note}). "
            "Heuristic only — not hydraulic affinity-law physics."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _project_gas(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Gas condition using the same bands as ``app.utilities.gas.health``.

    Absolute metrics: threshold comparisons on the projected value.
    Relative metrics (pressure/flow): |projected − nominal| / |nominal|
    against REL_DEV_WARN / HIGH / CRITICAL (identical to live Gas health).
    """
    unit = _unit_for(param)
    condition = "HEALTHY"
    potential_alert = False
    risk = "low"
    refs: list[str] = []
    action = "Continue normal monitoring."

    if param == "compressor_load_pct":
        refs = [
            f"LOAD_WARN={gas_health.LOAD_WARN}",
            f"LOAD_HIGH={gas_health.LOAD_HIGH}",
            f"LOAD_CRITICAL={gas_health.LOAD_CRITICAL}",
        ]
        if projected >= gas_health.LOAD_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Reduce compressor duty or shed non-critical demand; inspect cooling and surge margin."
        elif projected >= gas_health.LOAD_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Prepare load relief; verify vibration and discharge temperature trends."
        elif projected >= gas_health.LOAD_WARN:
            condition, risk = "STABLE", "medium"
            action = "Increase monitoring cadence on compressor load and vibration."
        explanation = (
            f"Compressor load {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Bands warn≥{gas_health.LOAD_WARN}, high≥{gas_health.LOAD_HIGH}, "
            f"critical≥{gas_health.LOAD_CRITICAL}."
        )
    elif param == "vibration_mm_s":
        refs = [
            f"VIBE_WARN={gas_health.VIBE_WARN}",
            f"VIBE_HIGH={gas_health.VIBE_HIGH}",
            f"VIBE_CRITICAL={gas_health.VIBE_CRITICAL}",
        ]
        if projected >= gas_health.VIBE_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Immediate mechanical inspection; reduce load and check alignment/bearings."
        elif projected >= gas_health.VIBE_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Investigate vibration source; schedule predictive maintenance check."
        elif projected >= gas_health.VIBE_WARN:
            condition, risk = "STABLE", "medium"
            action = "Watch vibration trend; confirm mounting and balance."
        explanation = (
            f"Vibration {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Bands warn≥{gas_health.VIBE_WARN}, high≥{gas_health.VIBE_HIGH}, "
            f"critical≥{gas_health.VIBE_CRITICAL} mm/s."
        )
    elif param == "temperature_c":
        refs = [
            f"TEMP_WARN={gas_health.TEMP_WARN}",
            f"TEMP_HIGH={gas_health.TEMP_HIGH}",
            f"TEMP_CRITICAL={gas_health.TEMP_CRITICAL}",
        ]
        if projected >= gas_health.TEMP_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Urgent thermal inspection; reduce load and verify cooling path."
        elif projected >= gas_health.TEMP_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Investigate process temperature rise; consider load reduction."
        elif projected >= gas_health.TEMP_WARN:
            condition, risk = "STABLE", "medium"
            action = "Monitor temperature trend closely."
        explanation = (
            f"Temperature {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Bands warn≥{gas_health.TEMP_WARN}, high≥{gas_health.TEMP_HIGH}, "
            f"critical≥{gas_health.TEMP_CRITICAL} °C."
        )
    elif param == "leak_indicator":
        refs = [
            f"LEAK_WARN={gas_health.LEAK_WARN}",
            f"LEAK_HIGH={gas_health.LEAK_HIGH}",
            f"LEAK_CRITICAL={gas_health.LEAK_CRITICAL}",
        ]
        if projected >= gas_health.LEAK_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Treat as critical leak-indicator event (POC); isolate segment if operable."
        elif projected >= gas_health.LEAK_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Increase leak survey cadence; verify seals and joint integrity."
        elif projected >= gas_health.LEAK_WARN:
            condition, risk = "STABLE", "medium"
            action = "Continue elevated monitoring of leak indicator (synthetic POC)."
        explanation = (
            f"Leak indicator {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Synthetic POC bands warn≥{gas_health.LEAK_WARN}, high≥{gas_health.LEAK_HIGH}, "
            f"critical≥{gas_health.LEAK_CRITICAL} (not certified CH₄)."
        )
    elif param == "gas_quality_pct":
        # Lower quality is worse (same ordering as gas.health evaluate_alerts).
        refs = [
            f"QUALITY_WARN={gas_health.QUALITY_WARN}",
            f"QUALITY_HIGH={gas_health.QUALITY_HIGH}",
            f"QUALITY_CRITICAL={gas_health.QUALITY_CRITICAL}",
        ]
        if projected <= gas_health.QUALITY_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = "Hold downstream delivery pending quality confirmation; check upstream feedstock."
        elif projected <= gas_health.QUALITY_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Increase quality sampling; investigate contamination or blending."
        elif projected <= gas_health.QUALITY_WARN:
            condition, risk = "STABLE", "medium"
            action = "Monitor gas quality trend; verify analyzer calibration."
        explanation = (
            f"Gas quality {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Degradation bands warn≤{gas_health.QUALITY_WARN}, high≤{gas_health.QUALITY_HIGH}, "
            f"critical≤{gas_health.QUALITY_CRITICAL}."
        )
    elif param == "valve_position_pct":
        refs = [
            f"VALVE_WARN_LOW={gas_health.VALVE_WARN_LOW}",
            f"VALVE_WARN_HIGH={gas_health.VALVE_WARN_HIGH}",
            f"VALVE_HIGH_LOW={gas_health.VALVE_HIGH_LOW}",
            f"VALVE_HIGH_HIGH={gas_health.VALVE_HIGH_HIGH}",
        ]
        if projected <= gas_health.VALVE_HIGH_LOW or projected >= gas_health.VALVE_HIGH_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Verify regulator setpoints and actuator travel; avoid extreme valve positions."
        elif projected <= gas_health.VALVE_WARN_LOW or projected >= gas_health.VALVE_WARN_HIGH:
            condition, risk = "STABLE", "medium"
            action = "Watch valve travel; confirm demand vs setpoint."
        explanation = (
            f"Valve position {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Warn outside [{gas_health.VALVE_WARN_LOW}, {gas_health.VALVE_WARN_HIGH}]; "
            f"high outside [{gas_health.VALVE_HIGH_LOW}, {gas_health.VALVE_HIGH_HIGH}]."
        )
    elif param in {"pressure_bar", "flow_rate_nm3_h"}:
        # Same relative-deviation math as gas.health._rel_deviation.
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            # Honest fallback: use live baseline as reference when profile nominal missing.
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as reference"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"

        if nominal is None:
            return _unavailable(
                param,
                "Scenario unavailable for this parameter (no nominal or usable baseline for relative band).",
            )

        deviation = abs(projected - nominal) / abs(nominal)
        refs = [
            f"REL_DEV_WARN={gas_health.REL_DEV_WARN}",
            f"REL_DEV_HIGH={gas_health.REL_DEV_HIGH}",
            f"REL_DEV_CRITICAL={gas_health.REL_DEV_CRITICAL}",
            f"nominal={round(nominal, 2)}",
            f"|Δ|/nominal={deviation:.4f}",
        ]
        label = "Pressure" if param == "pressure_bar" else "Flow"
        if deviation >= gas_health.REL_DEV_CRITICAL:
            condition, potential_alert, risk = "CRITICAL", True, "critical"
            action = (
                "Investigate pressure collapse / surge"
                if param == "pressure_bar"
                else "Investigate flow collapse / surge; check upstream supply and demand."
            )
        elif deviation >= gas_health.REL_DEV_HIGH:
            condition, potential_alert, risk = "AT RISK", True, "high"
            action = "Verify network demand and setpoints; inspect for leaks if pressure low."
        elif deviation >= gas_health.REL_DEV_WARN:
            condition, risk = "STABLE", "medium"
            action = f"Tune toward nominal {label.lower()}; continue monitoring."
        explanation = (
            f"{label} {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Relative deviation |projected−nominal|/|nominal| = {deviation:.3%} "
            f"({nominal_note}). Bands warn≥{gas_health.REL_DEV_WARN:.0%}, "
            f"high≥{gas_health.REL_DEV_HIGH:.0%}, critical≥{gas_health.REL_DEV_CRITICAL:.0%} "
            f"(asset_type={asset_type or 'n/a'})."
        )
    else:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Gas).")

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _project_communications(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Communications condition using ``app.utilities.communications.health``.

    Single-parameter what-if: evaluate alerts for the projected metric only, then
    ``condition_from_alerts`` (same precedence as live health, including link_down).
    Condition vocabulary matches live Comm: healthy | warning | high_risk |
    critical | unavailable. Not a network physics model.
    """
    unit = _unit_for(param)
    nominals: dict[str, float] = {}

    if param == "link_rtt_ms":
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            # Honest fallback when profile nominal missing — use live baseline.
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                "Scenario unavailable for this parameter "
                "(no nominal_link_rtt_ms or usable baseline).",
            )
        nominals["nominal_link_rtt_ms"] = float(nominal)
    elif param == "power_draw_w":
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                "Scenario unavailable for this parameter "
                "(no nominal_power_draw_w or usable baseline).",
            )
        nominals["nominal_power_draw_w"] = float(nominal)
    else:
        nominal_note = ""

    metrics: dict[str, float] = {param: float(projected)}
    # Single-parameter scenarios: when not projecting link_up, assume link remains up
    # so other metric bands are interpretable (matches Gas single-metric projections).
    if param != "link_up":
        metrics["link_up"] = 1.0

    alerts = communications_health.evaluate_alerts(
        metrics,
        asset_type=asset_type,
        nominals=nominals,
    )
    link_up_for_condition = (
        float(projected) if param == "link_up" else float(metrics["link_up"])
    )
    condition = communications_health.condition_from_alerts(
        alerts,
        has_telemetry=True,
        link_up=link_up_for_condition,
    )
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    if param == "link_rtt_ms":
        refs.extend(
            [
                f"RTT_DELTA_WARN={communications_health.RTT_DELTA_WARN}",
                f"RTT_DELTA_HIGH={communications_health.RTT_DELTA_HIGH}",
                f"RTT_DELTA_CRITICAL={communications_health.RTT_DELTA_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Link path unavailable — restore link before interpreting RTT.",
            "critical": "Investigate path quality; check adjacent POP/gateway RTT in zone.",
            "high_risk": "Increase path monitoring; compare peer Communications assets.",
            "warning": "Watch RTT trend; verify no planned maintenance on fibre path.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Link RTT {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Overage vs nominal uses Communications health bands "
            f"warn≥{communications_health.RTT_DELTA_WARN} ms, "
            f"high≥{communications_health.RTT_DELTA_HIGH} ms, "
            f"critical≥{communications_health.RTT_DELTA_CRITICAL} ms "
            f"({nominal_note}; asset_type={asset_type or 'n/a'})."
        )
    elif param == "packet_loss_pct":
        refs.extend(
            [
                f"LOSS_WARN={communications_health.LOSS_WARN}",
                f"LOSS_HIGH={communications_health.LOSS_HIGH}",
                f"LOSS_CRITICAL={communications_health.LOSS_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Link unavailable — restore link before interpreting loss.",
            "critical": "Treat as severe path loss; isolate segment if operable.",
            "high_risk": "Investigate packet loss source; check peer gateways.",
            "warning": "Increase monitoring cadence on packet loss.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Packet loss {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Absolute POC bands warn≥{communications_health.LOSS_WARN}%, "
            f"high≥{communications_health.LOSS_HIGH}%, "
            f"critical≥{communications_health.LOSS_CRITICAL}%."
        )
    elif param == "link_up":
        refs.append(f"LINK_DOWN={communications_health.LINK_DOWN}")
        action = (
            "Link projected down (link_up < LINK_DOWN) — restore physical/logical path; "
            "RTT/loss are not interpretable while link is down."
            if condition == "unavailable"
            else "Continue normal monitoring of link availability."
        )
        explanation = (
            f"Link up {baseline} → {projected} ({change_note}). "
            f"Communications health: link_up < {communications_health.LINK_DOWN} ⇒ "
            f"condition unavailable (dominates other severities)."
        )
    elif param == "cabinet_temp_c":
        refs.extend(
            [
                f"TEMP_WARN={communications_health.TEMP_WARN}",
                f"TEMP_HIGH={communications_health.TEMP_HIGH}",
                f"TEMP_CRITICAL={communications_health.TEMP_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Link unavailable — restore link; still inspect cabinet cooling.",
            "critical": "Urgent thermal inspection of edge cabinet; verify cooling.",
            "high_risk": "Investigate cabinet temperature rise; check ventilation.",
            "warning": "Monitor cabinet temperature trend closely.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Cabinet temperature {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Communications cabinet bands (not Gas/NEBS) warn≥{communications_health.TEMP_WARN}, "
            f"high≥{communications_health.TEMP_HIGH}, "
            f"critical≥{communications_health.TEMP_CRITICAL} °C."
        )
    elif param == "power_draw_w":
        refs.extend(
            [
                f"POWER_REL_WARN={communications_health.POWER_REL_WARN}",
                f"POWER_REL_HIGH={communications_health.POWER_REL_HIGH}",
            ]
        )
        action = {
            "unavailable": "Link unavailable — restore link; verify power feed separately.",
            "critical": "Investigate power anomaly on edge cabinet supply.",
            "high_risk": "Verify power draw vs nominal; inspect PSU/load.",
            "warning": "Watch power draw deviation from nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Power draw {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Secondary relative deviation vs nominal ({nominal_note}); "
            f"warn≥{communications_health.POWER_REL_WARN:.0%}, "
            f"high≥{communications_health.POWER_REL_HIGH:.0%} "
            f"(no power_draw_critical code — same as live Communications health)."
        )
    else:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Communications)."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _clamp_road_parameter(param: str, value: float) -> float:
    """Clamp projected Road metrics to documented valid domains."""
    if param == "congestion_index":
        return max(0.0, min(1.0, value))
    if param == "avg_speed_kmh":
        return max(0.0, value)
    if param == "surface_condition_index":
        return max(0.0, min(100.0, value))
    if param == "lane_availability":
        return max(0.0, min(1.0, value))
    return value


def _project_road(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
) -> ParameterProjection:
    """
    Project Road condition using ``app.utilities.road.health``.

    Single-parameter what-if: clamp to valid domain, evaluate alerts for the
    projected metric only, then ``condition_from_alerts`` (same precedence as
    live Road health). Condition vocabulary matches live Road:
    healthy | warning | high_risk | critical | unavailable.

    Not a traffic microsimulation, LOS model, or corridor routing engine.
    ``traffic_volume_vph`` is not a supported projection parameter.
    """
    if param not in ROAD_PARAMETERS:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Road).")

    unit = _unit_for(param)
    clamped = round(_clamp_road_parameter(param, float(projected)), 2)
    if abs(clamped - float(projected)) > 1e-9:
        change_note = f"{change_note}; clamped to valid domain → {clamped}"
    projected = clamped

    metrics: dict[str, float] = {param: float(projected)}
    alerts = road_health.evaluate_alerts(metrics, asset_type=asset_type)
    condition = road_health.condition_from_alerts(alerts, has_telemetry=True)
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    type_note = f"asset_type={asset_type or 'n/a'}"

    if param == "congestion_index":
        refs.extend(
            [
                f"CONGESTION_WARN={road_health.CONGESTION_WARN}",
                f"CONGESTION_HIGH={road_health.CONGESTION_HIGH}",
                f"CONGESTION_CRITICAL={road_health.CONGESTION_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Restore usable Road telemetry before interpreting congestion.",
            "critical": "Treat as severe congestion; prepare incident / diversion response.",
            "high_risk": "Increase corridor monitoring; prepare traffic management options.",
            "warning": "Watch congestion trend; verify no planned lane closures.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Congestion index {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Higher is worse. Road health bands warn≥{road_health.CONGESTION_WARN}, "
            f"high≥{road_health.CONGESTION_HIGH}, "
            f"critical≥{road_health.CONGESTION_CRITICAL} ({type_note}). "
            "Parameter threshold projection — not a traffic-flow simulation."
        )
    elif param == "avg_speed_kmh":
        refs.extend(
            [
                f"SPEED_WARN={road_health.SPEED_WARN}",
                f"SPEED_HIGH={road_health.SPEED_HIGH}",
                f"SPEED_CRITICAL={road_health.SPEED_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Restore usable Road telemetry before interpreting speed.",
            "critical": "Treat as severe speed drop; inspect incident / blockage risk.",
            "high_risk": "Investigate low average speed; check adjacent segments.",
            "warning": "Monitor average speed trend closely.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Average speed {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Lower is worse. Road health bands warn≤{road_health.SPEED_WARN}, "
            f"high≤{road_health.SPEED_HIGH}, "
            f"critical≤{road_health.SPEED_CRITICAL} km/h ({type_note}). "
            "Parameter threshold projection — not a traffic-flow simulation."
        )
    elif param == "surface_condition_index":
        refs.extend(
            [
                f"SURFACE_WARN={road_health.SURFACE_WARN}",
                f"SURFACE_HIGH={road_health.SURFACE_HIGH}",
                f"SURFACE_CRITICAL={road_health.SURFACE_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Restore usable Road telemetry before interpreting surface condition.",
            "critical": "Urgent pavement inspection; consider temporary speed / lane controls.",
            "high_risk": "Schedule surface inspection; verify maintenance backlog.",
            "warning": "Watch surface condition trend; plan maintenance window.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Surface condition {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Lower is worse. Road health bands warn≤{road_health.SURFACE_WARN}, "
            f"high≤{road_health.SURFACE_HIGH}, "
            f"critical≤{road_health.SURFACE_CRITICAL} ({type_note}). "
            "Parameter threshold projection — not a pavement engineering model."
        )
    elif param == "lane_availability":
        refs.extend(
            [
                f"LANE_WARN={road_health.LANE_WARN}",
                f"LANE_HIGH={road_health.LANE_HIGH}",
                f"LANE_CRITICAL={road_health.LANE_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Restore usable Road telemetry before interpreting lane availability.",
            "critical": "Treat as severe capacity loss; coordinate incident / maintenance response.",
            "high_risk": "Investigate reduced lane availability; check work zones.",
            "warning": "Monitor lane availability; verify planned closures.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Lane availability {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Lower is worse. Road health bands warn≤{road_health.LANE_WARN}, "
            f"high≤{road_health.LANE_HIGH}, "
            f"critical≤{road_health.LANE_CRITICAL} ({type_note}). "
            "Parameter threshold projection — not a capacity / routing simulation."
        )
    else:
        return _unavailable(param, "Scenario unavailable for this parameter (not supported for Road).")

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _clamp_buildings_parameter(param: str, value: float) -> float:
    """Clamp projected Buildings metrics to documented POC domains."""
    if param in {"fire_panel_ok", "service_up"}:
        # Discrete states — same <0.5 fault semantics as live Buildings health.
        return 1.0 if float(value) >= buildings_health.FIRE_PANEL_FAULT else 0.0
    if param == "space_temp_c":
        return max(0.0, min(50.0, value))
    if param == "hvac_load_pct":
        return max(0.0, min(100.0, value))
    if param == "power_draw_kw":
        return max(0.0, value)
    return value


def _project_buildings(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Buildings condition using ``app.utilities.buildings.health``.

    Single-parameter what-if: clamp to POC domain, evaluate alerts for the
    projected metric (holding type-relevant discretes at OK/up when not the
    projected key), then ``condition_from_alerts`` (same precedence as live).

    Not a BMS / life-safety / facilities physics model.
    POC ASSUMPTION — NOT BMS STANDARD.
    """
    if param not in BUILDINGS_PARAMETERS:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Buildings)."
        )

    unit = _unit_for(param)
    clamped = round(_clamp_buildings_parameter(param, float(projected)), 2)
    if abs(clamped - float(projected)) > 1e-9:
        change_note = f"{change_note}; clamped to valid domain → {clamped}"
    projected = clamped

    type_keys = set(BUILDINGS_ASSET_TYPE_METRICS.get(asset_type, []))
    metrics: dict[str, float] = {param: float(projected)}
    # Hold healthy discretes for interpretability when projecting continuous keys
    # (mirrors Comm holding link_up=1.0 when not projecting link).
    if param != "fire_panel_ok" and "fire_panel_ok" in type_keys:
        metrics["fire_panel_ok"] = 1.0
    if param != "service_up" and "service_up" in type_keys:
        metrics["service_up"] = 1.0

    nominals: dict[str, float] = {}
    nominal_note = ""
    if param == "power_draw_kw":
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                "Scenario unavailable for this parameter "
                "(no nominal_power_draw_kw or usable baseline).",
            )
        nominals["nominal_power_draw_kw"] = float(nominal)

    alerts = buildings_health.evaluate_alerts(
        metrics,
        asset_type=asset_type,
        nominals=nominals,
    )
    condition = buildings_health.condition_from_alerts(
        alerts,
        has_telemetry=True,
        fire_panel_ok=metrics.get("fire_panel_ok"),
        service_up=metrics.get("service_up"),
    )
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    type_note = f"asset_type={asset_type or 'n/a'}"
    poc = "POC ASSUMPTION — NOT BMS STANDARD."

    if param == "space_temp_c":
        refs.extend(
            [
                f"TEMP_WARN={buildings_health.TEMP_WARN}",
                f"TEMP_HIGH={buildings_health.TEMP_HIGH}",
                f"TEMP_CRITICAL={buildings_health.TEMP_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Service down — restore building service before interpreting temperature.",
            "critical": "Urgent thermal inspection; verify HVAC / occupancy load.",
            "high_risk": "Investigate elevated space temperature; check HVAC response.",
            "warning": "Monitor space temperature trend closely.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Space temperature {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Buildings health bands warn≥{buildings_health.TEMP_WARN}, "
            f"high≥{buildings_health.TEMP_HIGH}, "
            f"critical≥{buildings_health.TEMP_CRITICAL} °C ({type_note}). {poc}"
        )
    elif param == "hvac_load_pct":
        refs.extend(
            [
                f"LOAD_WARN={buildings_health.LOAD_WARN}",
                f"LOAD_HIGH={buildings_health.LOAD_HIGH}",
                f"LOAD_CRITICAL={buildings_health.LOAD_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Service down — restore building service before interpreting HVAC load.",
            "critical": "Treat as severe HVAC plant stress; inspect plant capacity.",
            "high_risk": "Investigate high HVAC load; verify setpoints and demand.",
            "warning": "Watch HVAC load trend; verify no planned maintenance.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"HVAC load {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Buildings health bands warn≥{buildings_health.LOAD_WARN}, "
            f"high≥{buildings_health.LOAD_HIGH}, "
            f"critical≥{buildings_health.LOAD_CRITICAL}% ({type_note}). {poc}"
        )
    elif param == "power_draw_kw":
        refs.extend(
            [
                f"POWER_REL_WARN={buildings_health.POWER_REL_WARN}",
                f"POWER_REL_HIGH={buildings_health.POWER_REL_HIGH}",
                f"POWER_REL_CRITICAL={buildings_health.POWER_REL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Service down — restore building service; verify power separately.",
            "critical": "Investigate power draw anomaly vs nominal; inspect feeders / plant.",
            "high_risk": "Verify power draw vs nominal; check HVAC / utility load.",
            "warning": "Watch power draw deviation from nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Power draw {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Secondary relative deviation vs nominal ({nominal_note}); "
            f"warn≥{buildings_health.POWER_REL_WARN:.0%}, "
            f"high≥{buildings_health.POWER_REL_HIGH:.0%}, "
            f"critical≥{buildings_health.POWER_REL_CRITICAL:.0%} ({type_note}). {poc}"
        )
    elif param == "fire_panel_ok":
        refs.append(f"FIRE_PANEL_FAULT={buildings_health.FIRE_PANEL_FAULT}")
        action = (
            "Fire panel projected fault/alarm — treat as critical life-safety follow-up "
            "(POC — not certified life-safety guidance)."
            if condition == "critical"
            else "Continue normal monitoring of fire panel status."
        )
        explanation = (
            f"Fire panel OK {baseline} → {projected} ({change_note}). "
            f"Buildings health: fire_panel_ok < {buildings_health.FIRE_PANEL_FAULT} ⇒ "
            f"condition critical (dominates continuous bands) ({type_note}). {poc}"
        )
    elif param == "service_up":
        refs.append(f"SERVICE_DOWN={buildings_health.SERVICE_DOWN}")
        action = (
            "Building service projected down — restore service before interpreting "
            "other Buildings metrics."
            if condition == "unavailable"
            else "Continue normal monitoring of building service availability."
        )
        explanation = (
            f"Service up {baseline} → {projected} ({change_note}). "
            f"Buildings health: service_up < {buildings_health.SERVICE_DOWN} ⇒ "
            f"condition unavailable (dominates other severities) ({type_note}). {poc}"
        )
    else:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Buildings)."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _clamp_renewables_parameter(param: str, value: float) -> float:
    """Clamp projected Renewables metrics to documented POC domains (sim-aligned)."""
    if param == "inverter_online":
        return 1.0 if float(value) >= renewables_health.INVERTER_OFFLINE else 0.0
    if param == "inverter_efficiency_pct":
        return max(0.0, min(100.0, value))
    if param == "active_power_kw":
        return max(0.0, min(1200.0, value))
    if param == "energy_today_kwh":
        return max(0.0, min(50_000.0, value))
    if param == "solar_irradiance_wm2":
        return max(0.0, min(1200.0, value))
    if param == "wind_speed_ms":
        return max(0.0, min(40.0, value))
    return value


def _project_renewables(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Renewables condition using ``app.utilities.renewables.health``.

    Single-parameter what-if: clamp to POC domain, evaluate alerts for the
    projected metric (holding ``inverter_online=1.0`` when not the projected key),
    then ``condition_from_alerts`` (same precedence as live).

    Not a plant / grid-code / power-flow physics model.
    POC ASSUMPTION — NOT CERTIFIED PLANT / GRID-CODE MODEL.
    """
    if param not in RENEWABLES_PARAMETERS:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Renewables)."
        )

    unit = _unit_for(param)
    clamped = round(_clamp_renewables_parameter(param, float(projected)), 2)
    if abs(clamped - float(projected)) > 1e-9:
        change_note = f"{change_note}; clamped to valid domain → {clamped}"
    projected = clamped

    type_keys = set(RENEWABLES_ASSET_TYPE_METRICS.get(asset_type, []))
    metrics: dict[str, float] = {param: float(projected)}
    # Hold inverter online when projecting continuous keys (Buildings discrete-hold parity).
    if param != "inverter_online" and "inverter_online" in type_keys:
        metrics["inverter_online"] = 1.0

    nominals: dict[str, float] = {}
    nominal_note = ""
    if param in {"active_power_kw", "inverter_efficiency_pct"}:
        profile_key = RENEWABLES_NOMINAL_PROFILE_KEYS[param]
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                f"Scenario unavailable for this parameter (no {profile_key} or usable baseline).",
            )
        nominals[profile_key] = float(nominal)

    alerts = renewables_health.evaluate_alerts(
        metrics,
        asset_type=asset_type,
        nominals=nominals,
    )
    condition = renewables_health.condition_from_alerts(
        alerts,
        has_telemetry=True,
        inverter_online=metrics.get("inverter_online"),
    )
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    type_note = f"asset_type={asset_type or 'n/a'}"
    poc = "POC ASSUMPTION — NOT CERTIFIED PLANT / GRID-CODE MODEL."

    if param == "inverter_online":
        refs.append(f"INVERTER_OFFLINE={renewables_health.INVERTER_OFFLINE}")
        action = (
            "Inverter projected offline — restore station path before interpreting "
            "generation metrics (POC — not grid-code guidance)."
            if condition == "unavailable"
            else "Continue normal monitoring of inverter online status."
        )
        explanation = (
            f"Inverter online {baseline} → {projected} ({change_note}). "
            f"Renewables health: inverter_online < {renewables_health.INVERTER_OFFLINE} ⇒ "
            f"condition unavailable (dominates continuous bands) ({type_note}). {poc}"
        )
    elif param == "active_power_kw":
        refs.extend(
            [
                f"POWER_SHORTFALL_WARN={renewables_health.POWER_SHORTFALL_WARN}",
                f"POWER_SHORTFALL_HIGH={renewables_health.POWER_SHORTFALL_HIGH}",
                f"POWER_SHORTFALL_CRITICAL={renewables_health.POWER_SHORTFALL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Inverter offline — restore station path before interpreting power.",
            "critical": "Investigate severe generation shortfall vs nominal.",
            "high_risk": "Verify active power shortfall vs nominal; check plant availability.",
            "warning": "Watch active power shortfall vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Active power {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Generation shortfall vs nominal ({nominal_note}); "
            f"warn≥{renewables_health.POWER_SHORTFALL_WARN:.0%}, "
            f"high≥{renewables_health.POWER_SHORTFALL_HIGH:.0%}, "
            f"critical≥{renewables_health.POWER_SHORTFALL_CRITICAL:.0%} under-production "
            f"({type_note}). {poc}"
        )
    elif param == "inverter_efficiency_pct":
        refs.extend(
            [
                f"EFF_DROP_WARN={renewables_health.EFF_DROP_WARN}",
                f"EFF_DROP_HIGH={renewables_health.EFF_DROP_HIGH}",
                f"EFF_DROP_CRITICAL={renewables_health.EFF_DROP_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Inverter offline — restore before interpreting efficiency.",
            "critical": "Investigate inverter efficiency collapse vs nominal.",
            "high_risk": "Verify inverter efficiency shortfall; check thermal / conversion path.",
            "warning": "Watch inverter efficiency vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Inverter efficiency {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Shortfall vs nominal ({nominal_note}); "
            f"warn≥{renewables_health.EFF_DROP_WARN} pts, "
            f"high≥{renewables_health.EFF_DROP_HIGH} pts, "
            f"critical≥{renewables_health.EFF_DROP_CRITICAL} pts ({type_note}). {poc}"
        )
    elif param == "solar_irradiance_wm2":
        refs.extend(
            [
                f"IRRADIANCE_LOW_WARN={renewables_health.IRRADIANCE_LOW_WARN}",
                f"IRRADIANCE_LOW_HIGH={renewables_health.IRRADIANCE_LOW_HIGH}",
            ]
        )
        action = {
            "high_risk": "Review low irradiance with stressed output pairing.",
            "warning": "Monitor irradiance vs output stress.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Solar irradiance {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Resource bands warn≤{renewables_health.IRRADIANCE_LOW_WARN}, "
            f"high≤{renewables_health.IRRADIANCE_LOW_HIGH} W/m² only escalate with "
            f"power shortfall ({type_note}). {poc}"
        )
    elif param == "wind_speed_ms":
        refs.extend(
            [
                f"WIND_LOW_WARN={renewables_health.WIND_LOW_WARN}",
                f"WIND_HIGH_WARN={renewables_health.WIND_HIGH_WARN}",
                f"WIND_EXTREME={renewables_health.WIND_EXTREME}",
            ]
        )
        action = {
            "high_risk": "Review extreme wind with stressed output pairing.",
            "warning": "Monitor elevated wind vs output stress.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Wind speed {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Resource bands low≤{renewables_health.WIND_LOW_WARN}, "
            f"elevated≥{renewables_health.WIND_HIGH_WARN}, "
            f"extreme≥{renewables_health.WIND_EXTREME} m/s only escalate with "
            f"power shortfall ({type_note}). {poc}"
        )
    elif param == "energy_today_kwh":
        refs.append("energy_today_kwh=counter_proxy_ignored_for_harsh_condition")
        action = "Continue normal monitoring — energy_today is a daily counter proxy."
        explanation = (
            f"Energy today {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Catalog-honest what-if only: energy_today_kwh does **not** drive harsh "
            f"live Renewables condition (U2.4) ({type_note}). {poc}"
        )
    else:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Renewables)."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _clamp_airport_parameter(param: str, value: float) -> float:
    """Clamp projected Airport metrics to documented POC domains (sim-aligned)."""
    if param in {"lighting_ok", "fuel_system_ok", "pump_online"}:
        return 1.0 if float(value) >= airport_health.DISCRETE_OFFLINE else 0.0
    if param in {"fuel_level_pct", "hvac_load_pct", "drainage_level_pct"}:
        return max(0.0, min(100.0, value))
    if param == "power_draw_kw":
        return max(0.0, value)
    if param == "space_temp_c":
        # POC clamp aligned with Airport simulator bounds (10–40).
        return max(10.0, min(40.0, value))
    return value


def _project_airport(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Airport condition using ``app.utilities.airport.health``.

    Single-parameter what-if: clamp to POC domain, evaluate alerts for the
    projected metric (holding type-relevant discretes at 1.0 when not the
    projected key), then ``condition_from_alerts`` (same precedence as live).

    Not an airside / ICAO / fuel-physics solver.
    POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD.
    """
    if param not in AIRPORT_PARAMETERS:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Airport)."
        )

    unit = _unit_for(param)
    clamped = round(_clamp_airport_parameter(param, float(projected)), 2)
    if abs(clamped - float(projected)) > 1e-9:
        change_note = f"{change_note}; clamped to valid domain → {clamped}"
    projected = clamped

    type_keys = set(AIRPORT_ASSET_TYPE_METRICS.get(asset_type, []))
    metrics: dict[str, float] = {param: float(projected)}
    # Hold healthy discretes when projecting continuous (or other discrete) keys.
    for discrete in ("lighting_ok", "fuel_system_ok", "pump_online"):
        if param != discrete and discrete in type_keys:
            metrics[discrete] = 1.0

    nominals: dict[str, float] = {}
    nominal_note = ""
    if param in AIRPORT_NOMINAL_PROFILE_KEYS:
        profile_key = AIRPORT_NOMINAL_PROFILE_KEYS[param]
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                f"Scenario unavailable for this parameter (no {profile_key} or usable baseline).",
            )
        nominals[profile_key] = float(nominal)

    alerts = airport_health.evaluate_alerts(
        metrics,
        asset_type=asset_type,
        nominals=nominals,
    )
    condition = airport_health.condition_from_alerts(
        alerts,
        has_telemetry=True,
        lighting_ok=metrics.get("lighting_ok"),
        fuel_system_ok=metrics.get("fuel_system_ok"),
        pump_online=metrics.get("pump_online"),
    )
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    type_note = f"asset_type={asset_type or 'n/a'}"
    poc = "POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD."

    if param in {"lighting_ok", "fuel_system_ok", "pump_online"}:
        refs.append(f"DISCRETE_OFFLINE={airport_health.DISCRETE_OFFLINE}")
        label = {
            "lighting_ok": "Airfield lighting",
            "fuel_system_ok": "Fuel system",
            "pump_online": "Drainage pump",
        }[param]
        action = (
            f"{label} projected offline — restore path before interpreting continuous "
            "Airport metrics (POC — not airside / ICAO guidance)."
            if condition == "unavailable"
            else f"Continue normal monitoring of {param}."
        )
        explanation = (
            f"{label} {baseline} → {projected} ({change_note}). "
            f"Airport health: {param} < {airport_health.DISCRETE_OFFLINE} ⇒ "
            f"condition unavailable (dominates continuous bands) ({type_note}). {poc}"
        )
    elif param == "power_draw_kw":
        refs.extend(
            [
                f"POWER_REL_WARN={airport_health.POWER_REL_WARN}",
                f"POWER_REL_HIGH={airport_health.POWER_REL_HIGH}",
                f"POWER_REL_CRITICAL={airport_health.POWER_REL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Discrete path offline — restore before interpreting power draw.",
            "critical": "Investigate critical power draw deviation vs nominal.",
            "high_risk": "Verify power draw relative deviation vs nominal.",
            "warning": "Watch power draw relative deviation from nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Power draw {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Relative deviation vs nominal ({nominal_note}); "
            f"warn≥{airport_health.POWER_REL_WARN:.0%}, "
            f"high≥{airport_health.POWER_REL_HIGH:.0%}, "
            f"critical≥{airport_health.POWER_REL_CRITICAL:.0%} ({type_note}). {poc}"
        )
    elif param == "fuel_level_pct":
        refs.extend(
            [
                f"FUEL_SHORTFALL_WARN={airport_health.FUEL_SHORTFALL_WARN}",
                f"FUEL_SHORTFALL_HIGH={airport_health.FUEL_SHORTFALL_HIGH}",
                f"FUEL_SHORTFALL_CRITICAL={airport_health.FUEL_SHORTFALL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Fuel system offline — restore before interpreting fuel level.",
            "critical": "Investigate critical fuel level shortfall vs nominal.",
            "high_risk": "Verify fuel inventory shortfall vs nominal.",
            "warning": "Watch fuel level shortfall vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Fuel level {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Fuel shortfall vs nominal ({nominal_note}); "
            f"warn≥{airport_health.FUEL_SHORTFALL_WARN:.0%}, "
            f"high≥{airport_health.FUEL_SHORTFALL_HIGH:.0%}, "
            f"critical≥{airport_health.FUEL_SHORTFALL_CRITICAL:.0%} below nominal "
            f"({type_note}). {poc}"
        )
    elif param == "space_temp_c":
        refs.extend(
            [
                f"TEMP_WARN={airport_health.TEMP_WARN}",
                f"TEMP_HIGH={airport_health.TEMP_HIGH}",
                f"TEMP_CRITICAL={airport_health.TEMP_CRITICAL}",
            ]
        )
        action = {
            "critical": "Urgent terminal thermal inspection; verify HVAC response.",
            "high_risk": "Investigate elevated space temperature.",
            "warning": "Monitor space temperature trend closely.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Space temperature {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Airport health absolute bands warn≥{airport_health.TEMP_WARN}, "
            f"high≥{airport_health.TEMP_HIGH}, "
            f"critical≥{airport_health.TEMP_CRITICAL} °C ({type_note}). {poc}"
        )
    elif param == "hvac_load_pct":
        refs.extend(
            [
                f"HVAC_OVER_WARN={airport_health.HVAC_OVER_WARN}",
                f"HVAC_OVER_HIGH={airport_health.HVAC_OVER_HIGH}",
                f"HVAC_OVER_CRITICAL={airport_health.HVAC_OVER_CRITICAL}",
            ]
        )
        action = {
            "critical": "Treat as severe HVAC overload vs nominal; inspect plant capacity.",
            "high_risk": "Investigate high HVAC load overshoot vs nominal.",
            "warning": "Watch HVAC load overshoot vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"HVAC load {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Overshoot vs nominal ({nominal_note}); "
            f"warn≥{airport_health.HVAC_OVER_WARN:.0%}, "
            f"high≥{airport_health.HVAC_OVER_HIGH:.0%}, "
            f"critical≥{airport_health.HVAC_OVER_CRITICAL:.0%} above nominal "
            f"({type_note}). {poc}"
        )
    elif param == "drainage_level_pct":
        refs.extend(
            [
                f"DRAIN_OVER_WARN={airport_health.DRAIN_OVER_WARN}",
                f"DRAIN_OVER_HIGH={airport_health.DRAIN_OVER_HIGH}",
                f"DRAIN_OVER_CRITICAL={airport_health.DRAIN_OVER_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Pump offline — restore before interpreting drainage level.",
            "critical": "Investigate critical drainage flood stress vs nominal.",
            "high_risk": "Verify drainage level overshoot vs nominal.",
            "warning": "Watch drainage level overshoot vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Drainage level {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Drainage overshoot vs nominal ({nominal_note}); "
            f"warn≥{airport_health.DRAIN_OVER_WARN:.0%}, "
            f"high≥{airport_health.DRAIN_OVER_HIGH:.0%}, "
            f"critical≥{airport_health.DRAIN_OVER_CRITICAL:.0%} above nominal "
            f"({type_note}). {poc}"
        )
    else:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Airport)."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _clamp_rail_parameter(param: str, value: float) -> float:
    """Clamp projected Rail metrics to documented POC domains (sim-aligned)."""
    if param in {"signal_ok", "interlocking_ok", "substation_online"}:
        return 1.0 if float(value) >= rail_health.DISCRETE_OFFLINE else 0.0
    if param in {"traction_load_pct", "siding_occupancy_pct"}:
        return max(0.0, min(100.0, value))
    if param == "power_draw_kw":
        return max(0.0, value)
    if param == "voltage_kv":
        return max(0.0, value)
    return value


def _project_rail(
    param: str,
    baseline: float,
    projected: float,
    change_note: str,
    *,
    asset_type: str,
    nominal_value: float | None,
) -> ParameterProjection:
    """
    Project Rail condition using ``app.utilities.rail.health``.

    Single-parameter what-if: clamp to POC domain, evaluate alerts for the
    projected metric (holding type-relevant discretes at 1.0 when not the
    projected key), then ``condition_from_alerts`` (same precedence as live).

    Not a traction-power-flow / interlocking / CENELEC / timetable solver.
    POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.
    """
    if param not in RAIL_PARAMETERS:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Rail)."
        )

    unit = _unit_for(param)
    clamped = round(_clamp_rail_parameter(param, float(projected)), 2)
    if abs(clamped - float(projected)) > 1e-9:
        change_note = f"{change_note}; clamped to valid domain → {clamped}"
    projected = clamped

    type_keys = set(RAIL_ASSET_TYPE_METRICS.get(asset_type, []))
    metrics: dict[str, float] = {param: float(projected)}
    # Hold healthy discretes when projecting continuous (or other discrete) keys.
    for discrete in ("signal_ok", "interlocking_ok", "substation_online"):
        if param != discrete and discrete in type_keys:
            metrics[discrete] = 1.0

    nominals: dict[str, float] = {}
    nominal_note = ""
    if param in RAIL_NOMINAL_PROFILE_KEYS:
        profile_key = RAIL_NOMINAL_PROFILE_KEYS[param]
        nominal = float(nominal_value) if nominal_value is not None else None
        if nominal is None or abs(nominal) < 1e-9:
            nominal = baseline if abs(baseline) >= 1e-9 else None
            nominal_note = "profile nominal unavailable — using live baseline as nominal"
        else:
            nominal_note = f"profile nominal={round(nominal, 2)}{unit}"
        if nominal is None:
            return _unavailable(
                param,
                f"Scenario unavailable for this parameter (no {profile_key} or usable baseline).",
            )
        nominals[profile_key] = float(nominal)

    alerts = rail_health.evaluate_alerts(
        metrics,
        asset_type=asset_type,
        nominals=nominals,
    )
    condition = rail_health.condition_from_alerts(
        alerts,
        has_telemetry=True,
        signal_ok=metrics.get("signal_ok"),
        interlocking_ok=metrics.get("interlocking_ok"),
        substation_online=metrics.get("substation_online"),
    )
    risk = _LIVE_CONDITION_RISK.get(condition, "medium")
    potential_alert = condition in {"warning", "high_risk", "critical", "unavailable"}

    refs: list[str] = [f"condition={condition}", f"alerts={','.join(alerts) or 'none'}"]
    type_note = f"asset_type={asset_type or 'n/a'}"
    poc = "POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED."

    if param in {"signal_ok", "interlocking_ok", "substation_online"}:
        refs.append(f"DISCRETE_OFFLINE={rail_health.DISCRETE_OFFLINE}")
        label = {
            "signal_ok": "Signal path",
            "interlocking_ok": "Interlocking path",
            "substation_online": "Traction substation",
        }[param]
        action = (
            f"{label} projected offline — restore path before interpreting continuous "
            "Rail metrics (POC — not CENELEC / EN 50126 guidance)."
            if condition == "unavailable"
            else f"Continue normal monitoring of {param}."
        )
        explanation = (
            f"{label} {baseline} → {projected} ({change_note}). "
            f"Rail health: {param} < {rail_health.DISCRETE_OFFLINE} ⇒ "
            f"condition unavailable (dominates continuous bands) ({type_note}). {poc}"
        )
    elif param == "power_draw_kw":
        refs.extend(
            [
                f"POWER_REL_WARN={rail_health.POWER_REL_WARN}",
                f"POWER_REL_HIGH={rail_health.POWER_REL_HIGH}",
                f"POWER_REL_CRITICAL={rail_health.POWER_REL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Discrete path offline — restore before interpreting power draw.",
            "critical": "Investigate critical power draw deviation vs nominal.",
            "high_risk": "Verify power draw relative deviation vs nominal.",
            "warning": "Watch power draw relative deviation from nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Power draw {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Relative deviation vs nominal ({nominal_note}); "
            f"warn≥{rail_health.POWER_REL_WARN:.0%}, "
            f"high≥{rail_health.POWER_REL_HIGH:.0%}, "
            f"critical≥{rail_health.POWER_REL_CRITICAL:.0%} ({type_note}). {poc}"
        )
    elif param == "traction_load_pct":
        refs.extend(
            [
                f"TRACTION_OVER_WARN={rail_health.TRACTION_OVER_WARN}",
                f"TRACTION_OVER_HIGH={rail_health.TRACTION_OVER_HIGH}",
                f"TRACTION_OVER_CRITICAL={rail_health.TRACTION_OVER_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Substation offline — restore before interpreting traction load.",
            "critical": "Treat as severe traction overload vs nominal; inspect demand.",
            "high_risk": "Investigate high traction load overshoot vs nominal.",
            "warning": "Watch traction load overshoot vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Traction load {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Overshoot vs nominal ({nominal_note}); "
            f"warn≥{rail_health.TRACTION_OVER_WARN:.0%}, "
            f"high≥{rail_health.TRACTION_OVER_HIGH:.0%}, "
            f"critical≥{rail_health.TRACTION_OVER_CRITICAL:.0%} above nominal "
            f"({type_note}). {poc}"
        )
    elif param == "voltage_kv":
        refs.extend(
            [
                f"VOLTAGE_REL_WARN={rail_health.VOLTAGE_REL_WARN}",
                f"VOLTAGE_REL_HIGH={rail_health.VOLTAGE_REL_HIGH}",
                f"VOLTAGE_REL_CRITICAL={rail_health.VOLTAGE_REL_CRITICAL}",
            ]
        )
        action = {
            "unavailable": "Substation offline — restore before interpreting voltage.",
            "critical": "Investigate critical voltage collapse/swell vs nominal.",
            "high_risk": "Verify voltage relative deviation vs nominal.",
            "warning": "Watch voltage relative deviation from nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Voltage {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Relative deviation vs nominal ({nominal_note}); "
            f"warn≥{rail_health.VOLTAGE_REL_WARN:.0%}, "
            f"high≥{rail_health.VOLTAGE_REL_HIGH:.0%}, "
            f"critical≥{rail_health.VOLTAGE_REL_CRITICAL:.0%} ({type_note}). {poc}"
        )
    elif param == "siding_occupancy_pct":
        refs.extend(
            [
                f"OCC_OVER_WARN={rail_health.OCC_OVER_WARN}",
                f"OCC_OVER_HIGH={rail_health.OCC_OVER_HIGH}",
                f"OCC_OVER_CRITICAL={rail_health.OCC_OVER_CRITICAL}",
            ]
        )
        action = {
            "critical": "Investigate critical siding occupancy flood vs nominal.",
            "high_risk": "Verify siding occupancy overshoot vs nominal.",
            "warning": "Watch siding occupancy overshoot vs nominal.",
            "healthy": "Continue normal monitoring.",
        }.get(condition, "Continue normal monitoring.")
        explanation = (
            f"Siding occupancy {baseline}{unit} → {projected}{unit} ({change_note}). "
            f"Occupancy overshoot vs nominal ({nominal_note}); "
            f"warn≥{rail_health.OCC_OVER_WARN:.0%}, "
            f"high≥{rail_health.OCC_OVER_HIGH:.0%}, "
            f"critical≥{rail_health.OCC_OVER_CRITICAL:.0%} above nominal "
            f"({type_note}). {poc}"
        )
    else:
        return _unavailable(
            param, "Scenario unavailable for this parameter (not supported for Rail)."
        )

    return ParameterProjection(
        available=True,
        parameter=param,
        baseline_value=baseline,
        projected_value=projected,
        unit=unit,
        condition=condition,
        potential_alert=potential_alert,
        potential_risk=risk,
        explanation=explanation,
        recommended_action=action,
        rule_refs=refs,
    )


def _unavailable(param: str, reason: str) -> ParameterProjection:
    return ParameterProjection(
        available=False,
        parameter=param,
        baseline_value=None,
        projected_value=None,
        unit=_unit_for(param),
        condition="UNAVAILABLE",
        potential_alert=False,
        potential_risk="none",
        explanation=reason,
        recommended_action="Choose a supported parameter with live baseline telemetry.",
        rule_refs=[],
    )


def _unit_for(param: str) -> str:
    return {
        "load_pct": "%",
        "voltage_kv": "kV",
        "oil_temp_c": "°C",
        "pressure": "bar",
        "tank_level": "%",
        "reservoir_level": "%",
        "flow_rate": "m³/h",
        "pump_speed": "rpm",
        "compressor_load_pct": "%",
        "vibration_mm_s": "mm/s",
        "temperature_c": "°C",
        "leak_indicator": "0-1",
        "gas_quality_pct": "%",
        "pressure_bar": "bar",
        "flow_rate_nm3_h": "Nm³/h",
        "valve_position_pct": "%",
        "link_rtt_ms": "ms",
        "packet_loss_pct": "%",
        "link_up": "0/1",
        "cabinet_temp_c": "°C",
        "power_draw_w": "W",
        "congestion_index": "0-1",
        "avg_speed_kmh": "km/h",
        "surface_condition_index": "0-100",
        "lane_availability": "0-1",
        "traffic_volume_vph": "vehicles/hour",
        "space_temp_c": "°C",
        "hvac_load_pct": "%",
        "power_draw_kw": "kW",
        "fire_panel_ok": "0/1",
        "service_up": "0/1",
        "active_power_kw": "kW",
        "energy_today_kwh": "kWh",
        "solar_irradiance_wm2": "W/m²",
        "wind_speed_ms": "m/s",
        "inverter_efficiency_pct": "%",
        "inverter_online": "0/1",
        "lighting_ok": "0/1",
        "fuel_level_pct": "%",
        "fuel_system_ok": "0/1",
        "drainage_level_pct": "%",
        "pump_online": "0/1",
        "signal_ok": "0/1",
        "interlocking_ok": "0/1",
        "traction_load_pct": "%",
        "substation_online": "0/1",
        "siding_occupancy_pct": "%",
    }.get(param, "")
