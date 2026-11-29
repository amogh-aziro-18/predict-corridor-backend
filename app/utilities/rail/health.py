"""Rail live condition assessment — rule-based, telemetry + short-horizon trends.

POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.

Threshold provenance (U4.4):
- Discrete ``signal_ok`` / ``interlocking_ok`` / ``substation_online`` < 0.5 ⇒ unavailable
  (dominates continuous bands).
- Continuous stress is relative to U4.2 seed ``nominal_*`` (power deviation, traction
  overshoot, voltage collapse/swell, siding occupancy flood) with POC bands sized to
  U4.3 simulator walks/clamps.
- Calibrated so mixed-demo A/B stay healthier than C/D under degrading drifts.

Condition is derived ONLY from telemetry values, nominals, and temporal slopes.
Zone ID / scenario mode / WeatherService / Open-Meteo / AQI are NEVER decision inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

# --- Discrete states (float) ---
# POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
DISCRETE_OFFLINE = 0.5  # signal_ok / interlocking_ok / substation_online < 0.5 ⇒ unavailable

# --- Power draw relative deviation (fraction of nominal) ---
# POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
# (overdraw / collapse vs nominal_power_draw_kw; seed ~10.5–195 kW)
POWER_REL_WARN = 0.12
POWER_REL_HIGH = 0.22
POWER_REL_CRITICAL = 0.40

# --- Traction load relative overshoot (fraction of nominal above) ---
# POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
# (seed nominals ~55–62%)
TRACTION_OVER_WARN = 0.12
TRACTION_OVER_HIGH = 0.25
TRACTION_OVER_CRITICAL = 0.40
TRACTION_RISE_SLOPE = 0.35  # % per sample

# --- Voltage relative deviation (fraction of nominal; collapse or swell) ---
# POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
# (seed nominals ~24.5–25 kV)
VOLTAGE_REL_WARN = 0.08
VOLTAGE_REL_HIGH = 0.15
VOLTAGE_REL_CRITICAL = 0.28
VOLTAGE_FALL_SLOPE = -0.05  # kV per sample (collapse trend)

# --- Siding occupancy relative overshoot (fraction of nominal above) ---
# POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
# (seed nominals ~40–48%; flood stress = high occupancy)
OCC_OVER_WARN = 0.15
OCC_OVER_HIGH = 0.30
OCC_OVER_CRITICAL = 0.50
OCC_RISE_SLOPE = 0.40  # % per sample


@dataclass(frozen=True)
class MetricEvidence:
    metric_key: str
    latest: float | None
    mean: float | None = None
    slope: float | None = None


@dataclass
class RailConditionResult:
    """Explainable per-asset condition from Rail telemetry (not ML)."""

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
    Return Rail finding codes from latest metrics + optional slopes.

    ``asset_type`` is accepted for API parity; callers filter metrics to the
    type subset before invoking. Missing metrics / missing nominals are ignored
    (honest skip for that band).
    """
    del asset_type
    slopes = slopes or {}
    nominals = nominals or {}
    alerts: list[str] = []

    signal_ok = metrics.get("signal_ok")
    if signal_ok is not None and float(signal_ok) < DISCRETE_OFFLINE:
        alerts.append("signal_offline")

    interlocking = metrics.get("interlocking_ok")
    if interlocking is not None and float(interlocking) < DISCRETE_OFFLINE:
        alerts.append("interlocking_offline")

    substation = metrics.get("substation_online")
    if substation is not None and float(substation) < DISCRETE_OFFLINE:
        alerts.append("substation_offline")

    discrete_down = bool(
        {"signal_offline", "interlocking_offline", "substation_offline"} & set(alerts)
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

    traction = metrics.get("traction_load_pct")
    traction_over = _overshoot(traction, nominals.get("nominal_traction_load_pct"))
    if traction_over is not None:
        if traction_over >= TRACTION_OVER_CRITICAL:
            alerts.append("traction_load_critical")
        elif traction_over >= TRACTION_OVER_HIGH:
            alerts.append("traction_load_high")
        elif traction_over >= TRACTION_OVER_WARN:
            alerts.append("traction_load_elevated")

    voltage = metrics.get("voltage_kv")
    voltage_dev = _rel_deviation(voltage, nominals.get("nominal_voltage_kv"))
    if voltage_dev is not None:
        if voltage_dev >= VOLTAGE_REL_CRITICAL:
            alerts.append("voltage_critical")
        elif voltage_dev >= VOLTAGE_REL_HIGH:
            alerts.append("voltage_high")
        elif voltage_dev >= VOLTAGE_REL_WARN:
            alerts.append("voltage_elevated")

    occupancy = metrics.get("siding_occupancy_pct")
    occ_over = _overshoot(occupancy, nominals.get("nominal_siding_occupancy_pct"))
    if occ_over is not None:
        if occ_over >= OCC_OVER_CRITICAL:
            alerts.append("siding_occupancy_critical")
        elif occ_over >= OCC_OVER_HIGH:
            alerts.append("siding_occupancy_high")
        elif occ_over >= OCC_OVER_WARN:
            alerts.append("siding_occupancy_elevated")

    if (
        not discrete_down
        and traction_over is not None
        and traction_over >= TRACTION_OVER_WARN
        and slopes.get("traction_load_pct") is not None
        and slopes["traction_load_pct"] >= TRACTION_RISE_SLOPE
    ):
        alerts.append("traction_load_rising")

    if (
        not discrete_down
        and voltage_dev is not None
        and voltage_dev >= VOLTAGE_REL_WARN
        and slopes.get("voltage_kv") is not None
        and slopes["voltage_kv"] <= VOLTAGE_FALL_SLOPE
    ):
        alerts.append("voltage_falling")

    if (
        not discrete_down
        and occ_over is not None
        and occ_over >= OCC_OVER_WARN
        and slopes.get("siding_occupancy_pct") is not None
        and slopes["siding_occupancy_pct"] >= OCC_RISE_SLOPE
    ):
        alerts.append("siding_occupancy_rising")

    return alerts


def condition_from_alerts(
    alerts: list[str],
    *,
    has_telemetry: bool,
    signal_ok: float | None,
    interlocking_ok: float | None,
    substation_online: float | None,
) -> str:
    """
    Deterministic precedence (U4.4 locked):

    1. no usable telemetry → unavailable
    2. relevant discrete < 0.5 → unavailable (dominates)
    3. severe continuous (traction overload, voltage, occupancy, power) → critical
    4. elevated continuous → high_risk
    5. mild sustained degradation → warning
    6. else → healthy
    """
    if not has_telemetry:
        return "unavailable"
    if signal_ok is not None and float(signal_ok) < DISCRETE_OFFLINE:
        return "unavailable"
    if interlocking_ok is not None and float(interlocking_ok) < DISCRETE_OFFLINE:
        return "unavailable"
    if substation_online is not None and float(substation_online) < DISCRETE_OFFLINE:
        return "unavailable"

    critical = {
        "power_draw_critical",
        "traction_load_critical",
        "voltage_critical",
        "siding_occupancy_critical",
    }
    high = {
        "power_draw_high",
        "traction_load_high",
        "voltage_high",
        "siding_occupancy_high",
    }
    warning = {
        "power_draw_elevated",
        "traction_load_elevated",
        "voltage_elevated",
        "siding_occupancy_elevated",
        "traction_load_rising",
        "voltage_falling",
        "siding_occupancy_rising",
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
    # POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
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


def score_traction_load(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
    over = _overshoot(value, nominal)
    if over is None:
        return None
    if over < TRACTION_OVER_WARN:
        return 100.0
    if over < TRACTION_OVER_HIGH:
        return _clamp(100.0 - (over - TRACTION_OVER_WARN) * 150.0)
    if over < TRACTION_OVER_CRITICAL:
        return _clamp(70.0 - (over - TRACTION_OVER_HIGH) * 120.0)
    return _clamp(35.0 - (over - TRACTION_OVER_CRITICAL) * 80.0)


def score_voltage(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
    dev = _rel_deviation(value, nominal)
    if dev is None:
        return None
    if dev < VOLTAGE_REL_WARN:
        return 100.0
    if dev < VOLTAGE_REL_HIGH:
        return _clamp(100.0 - (dev - VOLTAGE_REL_WARN) * 200.0)
    if dev < VOLTAGE_REL_CRITICAL:
        return _clamp(70.0 - (dev - VOLTAGE_REL_HIGH) * 180.0)
    return _clamp(35.0 - (dev - VOLTAGE_REL_CRITICAL) * 100.0)


def score_siding_occupancy(value: float | None, nominal: float | None) -> float | None:
    # POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED
    over = _overshoot(value, nominal)
    if over is None:
        return None
    if over < OCC_OVER_WARN:
        return 100.0
    if over < OCC_OVER_HIGH:
        return _clamp(100.0 - (over - OCC_OVER_WARN) * 150.0)
    if over < OCC_OVER_CRITICAL:
        return _clamp(70.0 - (over - OCC_OVER_HIGH) * 100.0)
    return _clamp(35.0 - (over - OCC_OVER_CRITICAL) * 60.0)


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
        ("signal_ok", 0.35),
        ("interlocking_ok", 0.35),
        ("substation_online", 0.35),
    ):
        disc_s = score_discrete(metrics.get(key))
        if disc_s is not None:
            components.append((weight, disc_s))

    discrete_down = any(
        metrics.get(k) is not None and float(metrics[k]) < DISCRETE_OFFLINE
        for k in ("signal_ok", "interlocking_ok", "substation_online")
    )

    if not discrete_down:
        power_s = score_power_relative(
            metrics.get("power_draw_kw"),
            nominals.get("nominal_power_draw_kw"),
        )
        if power_s is not None:
            components.append((0.20, power_s))

        traction_s = score_traction_load(
            metrics.get("traction_load_pct"),
            nominals.get("nominal_traction_load_pct"),
        )
        if traction_s is not None:
            components.append((0.30, traction_s))

        voltage_s = score_voltage(
            metrics.get("voltage_kv"),
            nominals.get("nominal_voltage_kv"),
        )
        if voltage_s is not None:
            components.append((0.25, voltage_s))

        occ_s = score_siding_occupancy(
            metrics.get("siding_occupancy_pct"),
            nominals.get("nominal_siding_occupancy_pct"),
        )
        if occ_s is not None:
            components.append((0.30, occ_s))

    if not components:
        power_s = score_power_relative(
            metrics.get("power_draw_kw"),
            nominals.get("nominal_power_draw_kw"),
        )
        if power_s is not None:
            components.append((0.50, power_s))
        traction_s = score_traction_load(
            metrics.get("traction_load_pct"),
            nominals.get("nominal_traction_load_pct"),
        )
        if traction_s is not None:
            components.append((0.50, traction_s))

    if not components:
        return 90.0

    weight_sum = sum(w for w, _ in components)
    score = sum(w * s for w, s in components) / weight_sum

    slopes = slopes or {}
    if slopes.get("traction_load_pct", 0.0) >= TRACTION_RISE_SLOPE:
        score -= 3.0
    if slopes.get("voltage_kv", 0.0) <= VOLTAGE_FALL_SLOPE:
        score -= 3.0
    if slopes.get("siding_occupancy_pct", 0.0) >= OCC_RISE_SLOPE:
        score -= 3.0
    return round(_clamp(score), 1)


def blend_health(previous: float, computed: float, *, alpha: float = 0.35) -> float:
    return round(previous * (1.0 - alpha) + computed * alpha, 1)


def drivers_from_alerts(alerts: list[str]) -> list[str]:
    labels = {
        "signal_offline": "Signal path offline (POC)",
        "interlocking_offline": "Interlocking path offline (POC)",
        "substation_offline": "Traction substation offline (POC)",
        "power_draw_elevated": "Power draw deviation from nominal (POC)",
        "power_draw_high": "High power draw deviation from nominal (POC)",
        "power_draw_critical": "Critical power draw deviation from nominal (POC)",
        "traction_load_elevated": "Elevated traction load vs nominal (POC)",
        "traction_load_high": "High traction load vs nominal (POC)",
        "traction_load_critical": "Critical traction overload vs nominal (POC)",
        "traction_load_rising": "Rising traction load trend (POC)",
        "voltage_elevated": "Voltage deviation from nominal (POC)",
        "voltage_high": "High voltage deviation from nominal (POC)",
        "voltage_critical": "Critical voltage collapse/swell vs nominal (POC)",
        "voltage_falling": "Falling voltage trend (POC)",
        "siding_occupancy_elevated": "Elevated siding occupancy vs nominal (POC)",
        "siding_occupancy_high": "High siding occupancy vs nominal (POC)",
        "siding_occupancy_critical": "Critical siding occupancy flood vs nominal (POC)",
        "siding_occupancy_rising": "Rising siding occupancy trend (POC)",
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
) -> RailConditionResult:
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
        signal_ok=metrics.get("signal_ok"),
        interlocking_ok=metrics.get("interlocking_ok"),
        substation_online=metrics.get("substation_online"),
    )
    computed = weighted_health(metrics, nominals=nominals, slopes=slopes)
    health = blend_health(previous_health, computed) if has_telemetry else previous_health
    return RailConditionResult(
        asset_id=asset_id,
        utility_kind="rail",
        zone_id=zone_id,
        asset_type=asset_type,
        condition=condition,
        health_score=health,
        alert_codes=alerts,
        drivers=drivers_from_alerts(alerts),
        evidence=evidence,
        evaluated_at=datetime.now(timezone.utc),
    )
