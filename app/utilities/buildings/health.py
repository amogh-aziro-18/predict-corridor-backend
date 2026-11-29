"""Buildings live condition assessment — rule-based, telemetry + short-horizon trends.

POC ASSUMPTION — NOT BMS / LIFE-SAFETY / FACILITIES ENGINEERING STANDARD.

Threshold provenance (U1.4):
- Absolute bands for space_temp_c / hvac_load_pct are POC assumptions sized to
  the U1.3 Buildings simulator clamps and degrading drifts
  (see app/simulator/buildings/telemetry_generator.py).
- Power draw is secondary/contextual relative deviation vs nominal_power_draw_kw.
- Discrete fire_panel_ok / service_up use float thresholds (< 0.5).

Condition is derived ONLY from telemetry values and temporal slopes.
Zone ID / scenario mode / asset ID are NEVER used as decision inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# --- Discrete states (float) ---
# POC ASSUMPTION — NOT LIFE-SAFETY STANDARD
FIRE_PANEL_FAULT = 0.5  # fire_panel_ok < 0.5 ⇒ critical (dominates continuous)
SERVICE_DOWN = 0.5  # service_up < 0.5 ⇒ unavailable

# --- Space temperature (°C) — POC ASSUMPTION (sim clamp 10–45; nominal ~22–27) ---
TEMP_WARN = 32.0
TEMP_HIGH = 36.0
TEMP_CRITICAL = 40.0
TEMP_RISE_SLOPE = 0.25  # °C per sample

# --- HVAC load (%) — POC ASSUMPTION (sim clamp 0–100; nominal ~55–72) ---
LOAD_WARN = 80.0
LOAD_HIGH = 88.0
LOAD_CRITICAL = 95.0
LOAD_RISE_SLOPE = 0.40  # % per sample

# --- Power draw relative deviation (fraction of nominal) — secondary ---
POWER_REL_WARN = 0.12
POWER_REL_HIGH = 0.22
POWER_REL_CRITICAL = 0.40


@dataclass(frozen=True)
class MetricEvidence:
    metric_key: str
    latest: float | None
    mean: float | None = None
    slope: float | None = None


@dataclass
class BuildingsConditionResult:
    """Explainable per-asset condition from Buildings telemetry (not ML)."""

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


def evaluate_alerts(
    metrics: dict[str, float],
    *,
    slopes: dict[str, float] | None = None,
    asset_type: str = "",
    nominals: dict[str, float] | None = None,
) -> list[str]:
    """
    Return Buildings finding codes from latest metrics + optional slopes.

    ``asset_type`` is accepted for API parity; callers filter metrics to the
    type subset before invoking. Missing metrics are ignored.
    """
    del asset_type
    slopes = slopes or {}
    nominals = nominals or {}
    alerts: list[str] = []

    fire_ok = metrics.get("fire_panel_ok")
    if fire_ok is not None and float(fire_ok) < FIRE_PANEL_FAULT:
        alerts.append("fire_panel_fault")

    service_up = metrics.get("service_up")
    if service_up is not None and float(service_up) < SERVICE_DOWN:
        alerts.append("service_down")

    service_down = "service_down" in alerts
    fire_fault = "fire_panel_fault" in alerts

    # Continuous bands — still recorded when discrete faults dominate condition.
    temp = metrics.get("space_temp_c")
    if temp is not None:
        if temp >= TEMP_CRITICAL:
            alerts.append("space_temp_critical")
        elif temp >= TEMP_HIGH:
            alerts.append("space_temp_high")
        elif temp >= TEMP_WARN:
            alerts.append("space_temp_elevated")

    load = metrics.get("hvac_load_pct")
    if load is not None:
        if load >= LOAD_CRITICAL:
            alerts.append("hvac_load_critical")
        elif load >= LOAD_HIGH:
            alerts.append("hvac_load_high")
        elif load >= LOAD_WARN:
            alerts.append("hvac_load_elevated")

    if not service_down and not fire_fault:
        power = metrics.get("power_draw_kw")
        power_dev = _rel_deviation(power, nominals.get("nominal_power_draw_kw"))
        if power_dev is not None:
            if power_dev >= POWER_REL_CRITICAL:
                alerts.append("power_draw_critical")
            elif power_dev >= POWER_REL_HIGH:
                alerts.append("power_draw_high")
            elif power_dev >= POWER_REL_WARN:
                alerts.append("power_draw_elevated")

    temp_slope = slopes.get("space_temp_c")
    if (
        temp is not None
        and temp >= TEMP_WARN
        and temp_slope is not None
        and temp_slope >= TEMP_RISE_SLOPE
    ):
        alerts.append("space_temp_rising")

    load_slope = slopes.get("hvac_load_pct")
    if (
        load is not None
        and load >= LOAD_WARN
        and load_slope is not None
        and load_slope >= LOAD_RISE_SLOPE
    ):
        alerts.append("hvac_load_rising")

    return alerts


def condition_from_alerts(
    alerts: list[str],
    *,
    has_telemetry: bool,
    fire_panel_ok: float | None,
    service_up: float | None,
) -> str:
    """
    Deterministic precedence:

    1. no telemetry → unavailable
    2. service_up < 0.5 → unavailable
    3. fire_panel_ok < 0.5 → critical (dominates continuous)
    4. any critical continuous → critical
    5. any high → high_risk
    6. any warning/rising → warning
    7. healthy
    """
    if not has_telemetry:
        return "unavailable"
    if service_up is not None and float(service_up) < SERVICE_DOWN:
        return "unavailable"
    if fire_panel_ok is not None and float(fire_panel_ok) < FIRE_PANEL_FAULT:
        return "critical"

    critical = {
        "space_temp_critical",
        "hvac_load_critical",
        "power_draw_critical",
        "fire_panel_fault",
    }
    high = {
        "space_temp_high",
        "hvac_load_high",
        "power_draw_high",
    }
    warning = {
        "space_temp_elevated",
        "hvac_load_elevated",
        "power_draw_elevated",
        "space_temp_rising",
        "hvac_load_rising",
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


def score_space_temp(value: float | None) -> float | None:
    if value is None:
        return None
    if value < TEMP_WARN:
        return 100.0
    if value < TEMP_HIGH:
        return _clamp(100.0 - (value - TEMP_WARN) * 5.0)
    if value < TEMP_CRITICAL:
        return _clamp(70.0 - (value - TEMP_HIGH) * 5.0)
    return _clamp(35.0 - (value - TEMP_CRITICAL) * 2.0)


def score_hvac_load(value: float | None) -> float | None:
    if value is None:
        return None
    if value < LOAD_WARN:
        return 100.0
    if value < LOAD_HIGH:
        return _clamp(100.0 - (value - LOAD_WARN) * 3.0)
    if value < LOAD_CRITICAL:
        return _clamp(70.0 - (value - LOAD_HIGH) * 3.0)
    return _clamp(35.0 - (value - LOAD_CRITICAL) * 2.0)


def score_power_relative(value: float | None, nominal: float | None) -> float | None:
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


def score_fire_panel(value: float | None) -> float | None:
    if value is None:
        return None
    return 100.0 if float(value) >= FIRE_PANEL_FAULT else 15.0


def score_service_up(value: float | None) -> float | None:
    if value is None:
        return None
    return 100.0 if float(value) >= SERVICE_DOWN else 10.0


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

    fire_s = score_fire_panel(metrics.get("fire_panel_ok"))
    if fire_s is not None:
        components.append((0.35, fire_s))

    service_s = score_service_up(metrics.get("service_up"))
    if service_s is not None:
        components.append((0.30, service_s))

    temp_s = score_space_temp(metrics.get("space_temp_c"))
    if temp_s is not None:
        components.append((0.20, temp_s))

    load_s = score_hvac_load(metrics.get("hvac_load_pct"))
    if load_s is not None:
        components.append((0.20, load_s))

    service_down = (
        metrics.get("service_up") is not None
        and float(metrics["service_up"]) < SERVICE_DOWN
    )
    fire_fault = (
        metrics.get("fire_panel_ok") is not None
        and float(metrics["fire_panel_ok"]) < FIRE_PANEL_FAULT
    )
    if not service_down and not fire_fault:
        power_s = score_power_relative(
            metrics.get("power_draw_kw"), nominals.get("nominal_power_draw_kw")
        )
        if power_s is not None:
            components.append((0.10, power_s))

    if not components:
        return 90.0

    weight_sum = sum(w for w, _ in components)
    score = sum(w * s for w, s in components) / weight_sum

    slopes = slopes or {}
    if slopes.get("space_temp_c", 0.0) >= TEMP_RISE_SLOPE:
        score -= 4.0
    if slopes.get("hvac_load_pct", 0.0) >= LOAD_RISE_SLOPE:
        score -= 4.0
    return round(_clamp(score), 1)


def blend_health(previous: float, computed: float, *, alpha: float = 0.35) -> float:
    return round(previous * (1.0 - alpha) + computed * alpha, 1)


def drivers_from_alerts(alerts: list[str]) -> list[str]:
    labels = {
        "fire_panel_fault": "Fire panel fault / alarm (POC)",
        "service_down": "Building service down (unavailable)",
        "space_temp_elevated": "Elevated space temperature (POC)",
        "space_temp_high": "High space temperature (POC)",
        "space_temp_critical": "Critical space temperature (POC)",
        "space_temp_rising": "Rising space temperature trend (POC)",
        "hvac_load_elevated": "Elevated HVAC load (POC)",
        "hvac_load_high": "High HVAC load (POC)",
        "hvac_load_critical": "Critical HVAC load (POC)",
        "hvac_load_rising": "Rising HVAC load trend (POC)",
        "power_draw_elevated": "Power draw deviation from nominal",
        "power_draw_high": "High power draw deviation from nominal",
        "power_draw_critical": "Critical power draw deviation from nominal",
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
) -> BuildingsConditionResult:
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
        fire_panel_ok=metrics.get("fire_panel_ok"),
        service_up=metrics.get("service_up"),
    )
    computed = weighted_health(metrics, nominals=nominals, slopes=slopes)
    health = blend_health(previous_health, computed) if has_telemetry else previous_health
    return BuildingsConditionResult(
        asset_id=asset_id,
        utility_kind="buildings",
        zone_id=zone_id,
        asset_type=asset_type,
        condition=condition,
        health_score=health,
        alert_codes=alerts,
        drivers=drivers_from_alerts(alerts),
        evidence=evidence,
        evaluated_at=datetime.now(timezone.utc),
    )
