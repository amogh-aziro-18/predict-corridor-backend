"""Airport live condition assessment — rule-based, telemetry + short-horizon trends.

POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD.

Threshold provenance (U3.4):
- Discrete ``lighting_ok`` / ``fuel_system_ok`` / ``pump_online`` < 0.5 ⇒ unavailable
  (dominates continuous bands).
- Continuous stress is relative to U3.2 seed ``nominal_*`` (fuel collapse, HVAC
  overload, drainage flood, power draw stress) with POC absolute space-temp bands
  sized to U3.3 simulator walks/clamps.
- Calibrated so mixed-demo A/B stay healthier than C/D under degrading drifts.

Condition is derived ONLY from telemetry values, nominals, and temporal slopes.
Zone ID / scenario mode / WeatherService / Open-Meteo / AQI are NEVER decision inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

# --- Discrete states (float) ---
# POC ASSUMPTION — NOT AIRSIDE / ICAO STANDARD
DISCRETE_OFFLINE = 0.5  # lighting_ok / fuel_system_ok / pump_online < 0.5 ⇒ unavailable

# --- Power draw relative deviation (fraction of nominal) ---
# POC ASSUMPTION — NOT AIRSIDE CERTIFIED (overdraw / collapse vs nominal_power_draw_kw)
POWER_REL_WARN = 0.12
POWER_REL_HIGH = 0.22
POWER_REL_CRITICAL = 0.40

# --- Fuel level shortfall (fraction of nominal below) ---
# POC ASSUMPTION — NOT FUEL-QA STANDARD (seed nominals ~62–70%)
FUEL_SHORTFALL_WARN = 0.10
FUEL_SHORTFALL_HIGH = 0.20
FUEL_SHORTFALL_CRITICAL = 0.35
FUEL_FALL_SLOPE = -0.30  # % per sample

# --- Space temperature absolute bands (°C) ---
# POC ASSUMPTION — sim clamp 10–40; seed nominals ~24–25.5
TEMP_WARN = 28.0
TEMP_HIGH = 31.0
TEMP_CRITICAL = 34.0
TEMP_RISE_SLOPE = 0.15  # °C per sample

# --- HVAC load relative overshoot (fraction of nominal above) ---
# POC ASSUMPTION — seed nominals ~55–62%
HVAC_OVER_WARN = 0.12
HVAC_OVER_HIGH = 0.25
HVAC_OVER_CRITICAL = 0.40
HVAC_RISE_SLOPE = 0.35  # % per sample

# --- Drainage level relative overshoot (fraction of nominal above) ---
# POC ASSUMPTION — seed nominals ~35–42%; flood stress = high level
DRAIN_OVER_WARN = 0.15
DRAIN_OVER_HIGH = 0.30
DRAIN_OVER_CRITICAL = 0.50
DRAIN_RISE_SLOPE = 0.40  # % per sample


@dataclass(frozen=True)
class MetricEvidence:
    metric_key: str
    latest: float | None
    mean: float | None = None
    slope: float | None = None


@dataclass
class AirportConditionResult:
    """Explainable per-asset condition from Airport telemetry (not ML)."""

    asset_id: str
    utility_kind: str
    zone_id: str
    asset_type: str
    condition: str  # healthy | warning | high_risk | critical | unavailable
    health_score: float
    alert_codes: list[str] = field(default_factory=list)
    drivers: list[str] = field(default_factory=list)
    evidence: list[MetricEvidence] = field(default_factory=list)
    evaluated_at: datetime | None = None
    assessment_kind: str = "rule_based_condition_assessment"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def summarize_series(values: list[float]) -> tuple[float | None, float | None, float | None]:
    """Return (latest, mean, slope) for chronological values. Slope ≈ Δ per sample."""
    if not values:
        return None, None, None
    latest = float(values[-1])
    mean = sum(values) / len(values)
    if len(values) < 3:
        return latest, mean, 0.0
    slope = (float(values[-1]) - float(values[0])) / float(len(values) - 1)
    return latest, mean, slope


def _rel_deviation(value: float | None, nominal: float | None) -> float | None:
    if value is None or nominal is None or abs(float(nominal)) < 1e-9:
        return None
    return abs(float(value) - float(nominal)) / abs(float(nominal))


def _shortfall(value: float | None, nominal: float | None) -> float | None:
    """Fraction of nominal missing when value is below nominal (0 if at/above)."""
    if value is None or nominal is None or abs(float(nominal)) < 1e-9:
        return None
    shortfall = (float(nominal) - float(value)) / abs(float(nominal))
    return shortfall if shortfall > 0.0 else 0.0


def _overshoot(value: float | None, nominal: float | None) -> float | None:
    """Fraction of nominal exceeded when value is above nominal (0 if at/below)."""
    if value is None or nominal is None or abs(float(nominal)) < 1e-9:
        return None
    over = (float(value) - float(nominal)) / abs(float(nominal))
    return over if over > 0.0 else 0.0


def evaluate_alerts(
    metrics: dict[str, float],
    *,
    slopes: dict[str, float] | None = None,
    asset_type: str = "",
    nominals: dict[str, float] | None = None,
) -> list[str]:
    """
    Return Airport finding codes from latest metrics + optional slopes.

    ``asset_type`` is accepted for API parity; callers filter metrics to the
    type subset before invoking. Missing metrics are ignored.
    """
    del asset_type
    slopes = slopes or {}
    nominals = nominals or {}
    alerts: list[str] = []

    lighting = metrics.get("lighting_ok")
    if lighting is not None and float(lighting) < DISCRETE_OFFLINE:
        alerts.append("lighting_offline")

    fuel_ok = metrics.get("fuel_system_ok")
    if fuel_ok is not None and float(fuel_ok) < DISCRETE_OFFLINE:
        alerts.append("fuel_system_offline")

    pump = metrics.get("pump_online")
    if pump is not None and float(pump) < DISCRETE_OFFLINE:
        alerts.append("pump_offline")

    discrete_down = bool(
        {"lighting_offline", "fuel_system_offline", "pump_offline"} & set(alerts)
    )

    # Continuous bands — still recorded when discrete offline dominates condition.
    power = metrics.get("power_draw_kw")
    power_dev = _rel_deviation(power, nominals.get("nominal_power_draw_kw"))
    if power_dev is not None and not discrete_down:
        if power_dev >= POWER_REL_CRITICAL:
            alerts.append("power_draw_critical")
        elif power_dev >= POWER_REL_HIGH:
            alerts.append("power_draw_high")
        elif power_dev >= POWER_REL_WARN:
            alerts.append("power_draw_elevated")
    elif power_dev is not None and discrete_down and power_dev >= POWER_REL_HIGH:
        if power_dev >= POWER_REL_CRITICAL:
            alerts.append("power_draw_critical")
        else:
            alerts.append("power_draw_high")

    fuel = metrics.get("fuel_level_pct")
    fuel_short = _shortfall(fuel, nominals.get("nominal_fuel_level_pct"))
    if fuel_short is not None:
        if fuel_short >= FUEL_SHORTFALL_CRITICAL:
            alerts.append("fuel_level_critical")
        elif fuel_short >= FUEL_SHORTFALL_HIGH:
            alerts.append("fuel_level_high")
        elif fuel_short >= FUEL_SHORTFALL_WARN:
            alerts.append("fuel_level_elevated")

    temp = metrics.get("space_temp_c")
    if temp is not None:
        if temp >= TEMP_CRITICAL:
            alerts.append("space_temp_critical")
        elif temp >= TEMP_HIGH:
            alerts.append("space_temp_high")
        elif temp >= TEMP_WARN:
            alerts.append("space_temp_elevated")

    hvac = metrics.get("hvac_load_pct")
    hvac_over = _overshoot(hvac, nominals.get("nominal_hvac_load_pct"))
    if hvac_over is not None:
        if hvac_over >= HVAC_OVER_CRITICAL:
            alerts.append("hvac_load_critical")
        elif hvac_over >= HVAC_OVER_HIGH:
            alerts.append("hvac_load_high")
        elif hvac_over >= HVAC_OVER_WARN:
            alerts.append("hvac_load_elevated")

    drainage = metrics.get("drainage_level_pct")
    drain_over = _overshoot(drainage, nominals.get("nominal_drainage_level_pct"))
    if drain_over is not None:
        if drain_over >= DRAIN_OVER_CRITICAL:
            alerts.append("drainage_level_critical")
        elif drain_over >= DRAIN_OVER_HIGH:
            alerts.append("drainage_level_high")
        elif drain_over >= DRAIN_OVER_WARN:
            alerts.append("drainage_level_elevated")

    if (
        not discrete_down
        and fuel_short is not None
        and fuel_short >= FUEL_SHORTFALL_WARN
        and slopes.get("fuel_level_pct") is not None
        and slopes["fuel_level_pct"] <= FUEL_FALL_SLOPE
    ):
        alerts.append("fuel_level_falling")

    if (
        not discrete_down
        and temp is not None
        and temp >= TEMP_WARN
        and slopes.get("space_temp_c") is not None
        and slopes["space_temp_c"] >= TEMP_RISE_SLOPE
    ):
        alerts.append("space_temp_rising")

    if (
        not discrete_down
        and hvac_over is not None
        and hvac_over >= HVAC_OVER_WARN
        and slopes.get("hvac_load_pct") is not None
        and slopes["hvac_load_pct"] >= HVAC_RISE_SLOPE
    ):
        alerts.append("hvac_load_rising")

    if (
        not discrete_down
        and drain_over is not None
        and drain_over >= DRAIN_OVER_WARN
        and slopes.get("drainage_level_pct") is not None
        and slopes["drainage_level_pct"] >= DRAIN_RISE_SLOPE
    ):
        alerts.append("drainage_level_rising")

    return alerts


def condition_from_alerts(
    alerts: list[str],
    *,
    has_telemetry: bool,
    lighting_ok: float | None,
    fuel_system_ok: float | None,
    pump_online: float | None,
) -> str:
    """
    Deterministic precedence (U3.4 locked):

    1. no usable telemetry → unavailable
    2. relevant discrete < 0.5 → unavailable (dominates)
    3. severe continuous (fuel collapse, HVAC overload, drainage flood, power) → critical
    4. elevated continuous → high_risk
    5. mild sustained degradation → warning
    6. else → healthy
    """
    if not has_telemetry:
        return "unavailable"
    if lighting_ok is not None and float(lighting_ok) < DISCRETE_OFFLINE:
        return "unavailable"
    if fuel_system_ok is not None and float(fuel_system_ok) < DISCRETE_OFFLINE:
        return "unavailable"
    if pump_online is not None and float(pump_online) < DISCRETE_OFFLINE:
        return "unavailable"

    critical = {
        "power_draw_critical",
        "fuel_level_critical",
        "space_temp_critical",
        "hvac_load_critical",
        "drainage_level_critical",
    }
    high = {
        "power_draw_high",
        "fuel_level_high",
        "space_temp_high",
        "hvac_load_high",
        "drainage_level_high",
    }
    warning = {
        "power_draw_elevated",
        "fuel_level_elevated",
        "space_temp_elevated",
        "hvac_load_elevated",
        "drainage_level_elevated",
        "fuel_level_falling",
        "space_temp_rising",
        "hvac_load_rising",
        "drainage_level_rising",
    }
    if any(c in critical for c in alerts):
        return "critical"
    if any(c in high for c in alerts):
        return "high_risk"
    if any(c in warning for c in alerts):
        return "warning"
    return "healthy"


def status_from_condition(condition: str, *, current: str = "operational") -> str:
    """Repository-compatible status mapping (peer parity)."""
    if current == "maintenance":
        return "maintenance"
    if condition == "critical":
        return "degraded"
    if condition in {"high_risk", "warning"}:
        return "degraded"
    if condition == "unavailable":
        return current
    return "operational"


def score_power_relative(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT AIRSIDE CERTIFIED
    dev = _rel_deviation(value, nominal)
    if dev is None:
        return None
    if dev < POWER_REL_WARN:
        return 100.0
    if dev < POWER_REL_HIGH:
        return _clamp(100.0 - (dev - POWER_REL_WARN) * 200.0)
    if dev < POWER_REL_CRITICAL:
        return _clamp(70.0 - (dev - POWER_REL_HIGH) * 150.0)
    return _clamp(35.0 - (dev - POWER_REL_CRITICAL) * 80.0)


def score_fuel_level(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT FUEL-QA STANDARD
    shortfall = _shortfall(value, nominal)
    if shortfall is None:
        return None
    if shortfall < FUEL_SHORTFALL_WARN:
        return 100.0
    if shortfall < FUEL_SHORTFALL_HIGH:
        return _clamp(100.0 - (shortfall - FUEL_SHORTFALL_WARN) * 200.0)
    if shortfall < FUEL_SHORTFALL_CRITICAL:
        return _clamp(70.0 - (shortfall - FUEL_SHORTFALL_HIGH) * 150.0)
    return _clamp(35.0 - (shortfall - FUEL_SHORTFALL_CRITICAL) * 80.0)


def score_space_temp(value: float | None) -> float | None:
    # POC ASSUMPTION — NOT AIRSIDE / ICAO STANDARD
    if value is None:
        return None
    if value < TEMP_WARN:
        return 100.0
    if value < TEMP_HIGH:
        return _clamp(100.0 - (value - TEMP_WARN) * 5.0)
    if value < TEMP_CRITICAL:
        return _clamp(70.0 - (value - TEMP_HIGH) * 5.0)
    return _clamp(35.0 - (value - TEMP_CRITICAL) * 2.0)


def score_hvac_load(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT AIRSIDE CERTIFIED
    over = _overshoot(value, nominal)
    if over is None:
        return None
    if over < HVAC_OVER_WARN:
        return 100.0
    if over < HVAC_OVER_HIGH:
        return _clamp(100.0 - (over - HVAC_OVER_WARN) * 150.0)
    if over < HVAC_OVER_CRITICAL:
        return _clamp(70.0 - (over - HVAC_OVER_HIGH) * 120.0)
    return _clamp(35.0 - (over - HVAC_OVER_CRITICAL) * 80.0)


def score_drainage(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT AIRSIDE / DRAINAGE ENGINEERING STANDARD
    over = _overshoot(value, nominal)
    if over is None:
        return None
    if over < DRAIN_OVER_WARN:
        return 100.0
    if over < DRAIN_OVER_HIGH:
        return _clamp(100.0 - (over - DRAIN_OVER_WARN) * 150.0)
    if over < DRAIN_OVER_CRITICAL:
        return _clamp(70.0 - (over - DRAIN_OVER_HIGH) * 100.0)
    return _clamp(35.0 - (over - DRAIN_OVER_CRITICAL) * 60.0)


def score_discrete(value: float | None) -> float | None:
    if value is None:
        return None
    return 100.0 if float(value) >= DISCRETE_OFFLINE else 10.0


def weighted_health(
    metrics: dict[str, float],
    *,
    nominals: dict[str, float] | None = None,
    slopes: dict[str, float] | None = None,
) -> float:
    """
    Operational health score (0–100) from metric bands + mild trend penalties.

    Transparent rule-based operational score — not an ML prediction or confidence.
    """
    nominals = nominals or {}
    components: list[tuple[float, float]] = []

    for key, weight in (
        ("lighting_ok", 0.35),
        ("fuel_system_ok", 0.35),
        ("pump_online", 0.35),
    ):
        disc_s = score_discrete(metrics.get(key))
        if disc_s is not None:
            components.append((weight, disc_s))

    discrete_down = any(
        metrics.get(k) is not None and float(metrics[k]) < DISCRETE_OFFLINE
        for k in ("lighting_ok", "fuel_system_ok", "pump_online")
    )

    if not discrete_down:
        power_s = score_power_relative(
            metrics.get("power_draw_kw"),
            nominals.get("nominal_power_draw_kw"),
        )
        if power_s is not None:
            components.append((0.20, power_s))

        fuel_s = score_fuel_level(
            metrics.get("fuel_level_pct"),
            nominals.get("nominal_fuel_level_pct"),
        )
        if fuel_s is not None:
            components.append((0.30, fuel_s))

        temp_s = score_space_temp(metrics.get("space_temp_c"))
        if temp_s is not None:
            components.append((0.25, temp_s))

        hvac_s = score_hvac_load(
            metrics.get("hvac_load_pct"),
            nominals.get("nominal_hvac_load_pct"),
        )
        if hvac_s is not None:
            components.append((0.25, hvac_s))

        drain_s = score_drainage(
            metrics.get("drainage_level_pct"),
            nominals.get("nominal_drainage_level_pct"),
        )
        if drain_s is not None:
            components.append((0.30, drain_s))

    if not components:
        power_s = score_power_relative(
            metrics.get("power_draw_kw"),
            nominals.get("nominal_power_draw_kw"),
        )
        if power_s is not None:
            components.append((0.50, power_s))
        fuel_s = score_fuel_level(
            metrics.get("fuel_level_pct"),
            nominals.get("nominal_fuel_level_pct"),
        )
        if fuel_s is not None:
            components.append((0.50, fuel_s))

    if not components:
        return 90.0

    weight_sum = sum(w for w, _ in components)
    score = sum(w * s for w, s in components) / weight_sum

    slopes = slopes or {}
    if slopes.get("fuel_level_pct", 0.0) <= FUEL_FALL_SLOPE:
        score -= 4.0
    if slopes.get("space_temp_c", 0.0) >= TEMP_RISE_SLOPE:
        score -= 3.0
    if slopes.get("hvac_load_pct", 0.0) >= HVAC_RISE_SLOPE:
        score -= 3.0
    if slopes.get("drainage_level_pct", 0.0) >= DRAIN_RISE_SLOPE:
        score -= 3.0
    return round(_clamp(score), 1)


def blend_health(previous: float, computed: float, *, alpha: float = 0.35) -> float:
    return round(previous * (1.0 - alpha) + computed * alpha, 1)


def drivers_from_alerts(alerts: list[str]) -> list[str]:
    labels = {
        "lighting_offline": "Airfield lighting path offline (POC)",
        "fuel_system_offline": "Fuel system path offline (POC)",
        "pump_offline": "Apron drainage pump offline (POC)",
        "power_draw_elevated": "Power draw deviation from nominal (POC)",
        "power_draw_high": "High power draw deviation from nominal (POC)",
        "power_draw_critical": "Critical power draw deviation from nominal (POC)",
        "fuel_level_elevated": "Fuel level shortfall vs nominal (POC)",
        "fuel_level_high": "High fuel level shortfall vs nominal (POC)",
        "fuel_level_critical": "Critical fuel level collapse vs nominal (POC)",
        "fuel_level_falling": "Falling fuel level trend (POC)",
        "space_temp_elevated": "Elevated space temperature (POC)",
        "space_temp_high": "High space temperature (POC)",
        "space_temp_critical": "Critical space temperature (POC)",
        "space_temp_rising": "Rising space temperature trend (POC)",
        "hvac_load_elevated": "Elevated HVAC load vs nominal (POC)",
        "hvac_load_high": "High HVAC load vs nominal (POC)",
        "hvac_load_critical": "Critical HVAC overload vs nominal (POC)",
        "hvac_load_rising": "Rising HVAC load trend (POC)",
        "drainage_level_elevated": "Elevated drainage level vs nominal (POC)",
        "drainage_level_high": "High drainage level vs nominal (POC)",
        "drainage_level_critical": "Critical drainage flood stress vs nominal (POC)",
        "drainage_level_rising": "Rising drainage level trend (POC)",
    }
    return [labels.get(code, code) for code in alerts]


def evaluate_asset_condition(
    *,
    asset_id: str,
    zone_id: str,
    asset_type: str,
    metrics: dict[str, float],
    series_by_metric: dict[str, list[float]] | None = None,
    nominals: dict[str, float] | None = None,
    previous_health: float = 90.0,
) -> AirportConditionResult:
    """
    Full rule-based assessment with optional temporal series per metric.

    ``zone_id`` is recorded for provenance only — never used in threshold logic.
    """
    series_by_metric = series_by_metric or {}
    nominals = nominals or {}
    slopes: dict[str, float] = {}
    evidence: list[MetricEvidence] = []
    for key, values in series_by_metric.items():
        latest, mean, slope = summarize_series(values)
        if slope is not None:
            slopes[key] = slope
        evidence.append(MetricEvidence(metric_key=key, latest=latest, mean=mean, slope=slope))
    for key, value in metrics.items():
        if not any(e.metric_key == key for e in evidence):
            evidence.append(MetricEvidence(metric_key=key, latest=value, mean=value, slope=0.0))

    alerts = evaluate_alerts(
        metrics,
        slopes=slopes,
        asset_type=asset_type,
        nominals=nominals,
    )
    has_telemetry = bool(metrics)
    condition = condition_from_alerts(
        alerts,
        has_telemetry=has_telemetry,
        lighting_ok=metrics.get("lighting_ok"),
        fuel_system_ok=metrics.get("fuel_system_ok"),
        pump_online=metrics.get("pump_online"),
    )
    computed = weighted_health(metrics, nominals=nominals, slopes=slopes)
    health = blend_health(previous_health, computed) if has_telemetry else previous_health
    return AirportConditionResult(
        asset_id=asset_id,
        utility_kind="airport",
        zone_id=zone_id,
        asset_type=asset_type,
        condition=condition,
        health_score=health,
        alert_codes=alerts,
        drivers=drivers_from_alerts(alerts),
        evidence=evidence,
        evaluated_at=datetime.now(timezone.utc),
    )
