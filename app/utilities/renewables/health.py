"""Renewables live condition assessment — rule-based, telemetry + short-horizon trends.

POC ASSUMPTION — NOT ENGINEERING / GRID-CODE STANDARD.

Threshold provenance (U2.4):
- Relative **power shortfall** vs ``nominal_active_power_kw`` — direction inverted vs
  Buildings overdraw: for generation assets, **low power vs nominal is stress**.
- Efficiency shortfall vs ``nominal_inverter_efficiency_pct``.
- Resource bands (irradiance / wind) are secondary POC clamps sized to U2.3 walks.
- ``energy_today_kwh`` is a daily-counter proxy — does **not** drive harsh condition.
- Discrete ``inverter_online`` < 0.5 ⇒ unavailable (station path down dominates).

Condition is derived ONLY from telemetry values, nominals, and temporal slopes.
Zone ID / scenario mode / WeatherService / Open-Meteo / AQI are NEVER decision inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

# --- Discrete states (float) ---
# POC ASSUMPTION — NOT ENGINEERING / GRID-CODE STANDARD
INVERTER_OFFLINE = 0.5  # inverter_online < 0.5 ⇒ unavailable

# --- Active power shortfall (fraction of nominal below) ---
# POC ASSUMPTION — generation stress = under-production vs nominal (not overdraw).
POWER_SHORTFALL_WARN = 0.12
POWER_SHORTFALL_HIGH = 0.22
POWER_SHORTFALL_CRITICAL = 0.40
POWER_FALL_SLOPE = -2.0  # kW per sample (negative = falling)

# --- Inverter efficiency shortfall (percentage points below nominal) ---
# POC ASSUMPTION — NOT CERTIFIED PLANT METERING
EFF_DROP_WARN = 2.0
EFF_DROP_HIGH = 4.0
EFF_DROP_CRITICAL = 8.0
EFF_FALL_SLOPE = -0.25  # % per sample

# --- Solar irradiance absolute bands (W/m²) — secondary resource stress ---
# POC ASSUMPTION — sim clamp 0–1200; nominals ~720–800
IRRADIANCE_LOW_WARN = 450.0
IRRADIANCE_LOW_HIGH = 280.0

# --- Wind speed absolute bands (m/s) — secondary resource stress ---
# POC ASSUMPTION — sim clamp 0–40; nominals ~8–9.5
WIND_LOW_WARN = 3.0
WIND_HIGH_WARN = 18.0
WIND_EXTREME = 25.0


@dataclass(frozen=True)
class MetricEvidence:
    metric_key: str
    latest: float | None
    mean: float | None = None
    slope: float | None = None


@dataclass
class RenewablesConditionResult:
    """Explainable per-asset condition from Renewables telemetry (not ML)."""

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


def _power_shortfall(value: float | None, nominal: float | None) -> float | None:
    """
    Fraction of nominal that is missing when output is below nominal.

    Returns None when value is at/above nominal (no generation shortfall).
    """
    if value is None or nominal is None or abs(float(nominal)) < 1e-9:
        return None
    shortfall = (float(nominal) - float(value)) / abs(float(nominal))
    return shortfall if shortfall > 0.0 else 0.0


def _efficiency_drop(value: float | None, nominal: float | None) -> float | None:
    """Percentage points below nominal efficiency (0 if at/above)."""
    if value is None or nominal is None:
        return None
    drop = float(nominal) - float(value)
    return drop if drop > 0.0 else 0.0


def evaluate_alerts(
    metrics: dict[str, float],
    *,
    slopes: dict[str, float] | None = None,
    asset_type: str = "",
    nominals: dict[str, float] | None = None,
) -> list[str]:
    """
    Return Renewables finding codes from latest metrics + optional slopes.

    ``asset_type`` is accepted for API parity; callers filter metrics to the
    type subset before invoking. Missing metrics are ignored.
    ``energy_today_kwh`` is intentionally ignored for harsh condition codes.
    """
    del asset_type
    slopes = slopes or {}
    nominals = nominals or {}
    alerts: list[str] = []

    online = metrics.get("inverter_online")
    if online is not None and float(online) < INVERTER_OFFLINE:
        alerts.append("inverter_offline")

    offline = "inverter_offline" in alerts

    # Continuous bands — still recorded when discrete offline dominates condition.
    power = metrics.get("active_power_kw")
    shortfall = _power_shortfall(power, nominals.get("nominal_active_power_kw"))
    if shortfall is not None and not offline:
        if shortfall >= POWER_SHORTFALL_CRITICAL:
            alerts.append("active_power_critical")
        elif shortfall >= POWER_SHORTFALL_HIGH:
            alerts.append("active_power_high")
        elif shortfall >= POWER_SHORTFALL_WARN:
            alerts.append("active_power_elevated")
    elif shortfall is not None and offline:
        # Still record severe shortfall evidence while offline for explainability.
        if shortfall >= POWER_SHORTFALL_CRITICAL:
            alerts.append("active_power_critical")
        elif shortfall >= POWER_SHORTFALL_HIGH:
            alerts.append("active_power_high")

    eff = metrics.get("inverter_efficiency_pct")
    eff_drop = _efficiency_drop(eff, nominals.get("nominal_inverter_efficiency_pct"))
    if eff_drop is not None:
        if eff_drop >= EFF_DROP_CRITICAL:
            alerts.append("inverter_efficiency_critical")
        elif eff_drop >= EFF_DROP_HIGH:
            alerts.append("inverter_efficiency_high")
        elif eff_drop >= EFF_DROP_WARN:
            alerts.append("inverter_efficiency_elevated")

    # Resource stress — only escalate when output is also stressed (POC pairing).
    power_stressed = shortfall is not None and shortfall >= POWER_SHORTFALL_WARN
    irradiance = metrics.get("solar_irradiance_wm2")
    if irradiance is not None and power_stressed and not offline:
        if irradiance <= IRRADIANCE_LOW_HIGH:
            alerts.append("solar_irradiance_critical_resource")
        elif irradiance <= IRRADIANCE_LOW_WARN:
            alerts.append("solar_irradiance_low")

    wind = metrics.get("wind_speed_ms")
    if wind is not None and power_stressed and not offline:
        if wind >= WIND_EXTREME or wind <= WIND_LOW_WARN:
            alerts.append("wind_speed_extreme")
        elif wind >= WIND_HIGH_WARN:
            alerts.append("wind_speed_elevated")

    power_slope = slopes.get("active_power_kw")
    if (
        not offline
        and shortfall is not None
        and shortfall >= POWER_SHORTFALL_WARN
        and power_slope is not None
        and power_slope <= POWER_FALL_SLOPE
    ):
        alerts.append("active_power_falling")

    eff_slope = slopes.get("inverter_efficiency_pct")
    if (
        not offline
        and eff_drop is not None
        and eff_drop >= EFF_DROP_WARN
        and eff_slope is not None
        and eff_slope <= EFF_FALL_SLOPE
    ):
        alerts.append("inverter_efficiency_falling")

    return alerts


def condition_from_alerts(
    alerts: list[str],
    *,
    has_telemetry: bool,
    inverter_online: float | None,
) -> str:
    """
    Deterministic precedence (U2.4 locked):

    1. no usable telemetry → unavailable
    2. inverter_online < 0.5 → unavailable (discrete offline dominates)
    3. severe power shortfall / efficiency collapse → critical
    4. elevated power / efficiency stress → high_risk
    5. extreme resource + stressed output → high_risk or warning
    6. mild sustained degradation → warning
    7. else → healthy
    """
    if not has_telemetry:
        return "unavailable"
    if inverter_online is not None and float(inverter_online) < INVERTER_OFFLINE:
        return "unavailable"

    critical = {
        "active_power_critical",
        "inverter_efficiency_critical",
    }
    high = {
        "active_power_high",
        "inverter_efficiency_high",
        "solar_irradiance_critical_resource",
        "wind_speed_extreme",
    }
    warning = {
        "active_power_elevated",
        "inverter_efficiency_elevated",
        "active_power_falling",
        "inverter_efficiency_falling",
        "solar_irradiance_low",
        "wind_speed_elevated",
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


def score_power_shortfall(value: float | None, nominal: float | None) -> float | None:
    shortfall = _power_shortfall(value, nominal)
    if shortfall is None:
        return None
    if shortfall < POWER_SHORTFALL_WARN:
        return 100.0
    if shortfall < POWER_SHORTFALL_HIGH:
        return _clamp(100.0 - (shortfall - POWER_SHORTFALL_WARN) * 200.0)
    if shortfall < POWER_SHORTFALL_CRITICAL:
        return _clamp(70.0 - (shortfall - POWER_SHORTFALL_HIGH) * 150.0)
    return _clamp(35.0 - (shortfall - POWER_SHORTFALL_CRITICAL) * 80.0)


def score_efficiency(value: float | None, nominal: float | None) -> float | None:
    drop = _efficiency_drop(value, nominal)
    if drop is None:
        return None
    if drop < EFF_DROP_WARN:
        return 100.0
    if drop < EFF_DROP_HIGH:
        return _clamp(100.0 - (drop - EFF_DROP_WARN) * 10.0)
    if drop < EFF_DROP_CRITICAL:
        return _clamp(70.0 - (drop - EFF_DROP_HIGH) * 8.0)
    return _clamp(35.0 - (drop - EFF_DROP_CRITICAL) * 4.0)


def score_inverter_online(value: float | None) -> float | None:
    if value is None:
        return None
    return 100.0 if float(value) >= INVERTER_OFFLINE else 10.0


def score_irradiance(value: float | None) -> float | None:
    if value is None:
        return None
    if value > IRRADIANCE_LOW_WARN:
        return 100.0
    if value > IRRADIANCE_LOW_HIGH:
        return _clamp(100.0 - (IRRADIANCE_LOW_WARN - value) * 0.15)
    return _clamp(55.0 - (IRRADIANCE_LOW_HIGH - value) * 0.1)


def score_wind(value: float | None) -> float | None:
    if value is None:
        return None
    if WIND_LOW_WARN < value < WIND_HIGH_WARN:
        return 100.0
    if value <= WIND_LOW_WARN:
        return _clamp(70.0 - (WIND_LOW_WARN - value) * 10.0)
    if value < WIND_EXTREME:
        return _clamp(85.0 - (value - WIND_HIGH_WARN) * 3.0)
    return _clamp(40.0 - (value - WIND_EXTREME) * 2.0)


def weighted_health(
    metrics: dict[str, float],
    *,
    nominals: dict[str, float] | None = None,
    slopes: dict[str, float] | None = None,
) -> float:
    """
    Operational health score (0–100) from metric bands + mild trend penalties.

    Transparent rule-based operational score — not an ML prediction or confidence.
    ``energy_today_kwh`` is excluded (daily counter proxy).
    """
    nominals = nominals or {}
    components: list[tuple[float, float]] = []

    online_s = score_inverter_online(metrics.get("inverter_online"))
    if online_s is not None:
        components.append((0.35, online_s))

    offline = (
        metrics.get("inverter_online") is not None
        and float(metrics["inverter_online"]) < INVERTER_OFFLINE
    )

    if not offline:
        power_s = score_power_shortfall(
            metrics.get("active_power_kw"),
            nominals.get("nominal_active_power_kw"),
        )
        if power_s is not None:
            components.append((0.30, power_s))

        eff_s = score_efficiency(
            metrics.get("inverter_efficiency_pct"),
            nominals.get("nominal_inverter_efficiency_pct"),
        )
        if eff_s is not None:
            components.append((0.25, eff_s))

        irr_s = score_irradiance(metrics.get("solar_irradiance_wm2"))
        if irr_s is not None:
            components.append((0.10, irr_s))

        wind_s = score_wind(metrics.get("wind_speed_ms"))
        if wind_s is not None:
            components.append((0.10, wind_s))

    if not components:
        # Solar/wind without inverter_online still score from available metrics.
        power_s = score_power_shortfall(
            metrics.get("active_power_kw"),
            nominals.get("nominal_active_power_kw"),
        )
        if power_s is not None:
            components.append((0.50, power_s))
        irr_s = score_irradiance(metrics.get("solar_irradiance_wm2"))
        if irr_s is not None:
            components.append((0.25, irr_s))
        wind_s = score_wind(metrics.get("wind_speed_ms"))
        if wind_s is not None:
            components.append((0.25, wind_s))

    if not components:
        return 90.0

    weight_sum = sum(w for w, _ in components)
    score = sum(w * s for w, s in components) / weight_sum

    slopes = slopes or {}
    if slopes.get("active_power_kw", 0.0) <= POWER_FALL_SLOPE:
        score -= 4.0
    if slopes.get("inverter_efficiency_pct", 0.0) <= EFF_FALL_SLOPE:
        score -= 4.0
    return round(_clamp(score), 1)


def blend_health(previous: float, computed: float, *, alpha: float = 0.35) -> float:
    return round(previous * (1.0 - alpha) + computed * alpha, 1)


def drivers_from_alerts(alerts: list[str]) -> list[str]:
    labels = {
        "inverter_offline": "Inverter offline / station path down",
        "active_power_elevated": "Active power shortfall vs nominal (POC)",
        "active_power_high": "High active power shortfall vs nominal (POC)",
        "active_power_critical": "Critical active power shortfall vs nominal (POC)",
        "active_power_falling": "Falling active power trend (POC)",
        "inverter_efficiency_elevated": "Inverter efficiency below nominal (POC)",
        "inverter_efficiency_high": "High inverter efficiency shortfall (POC)",
        "inverter_efficiency_critical": "Critical inverter efficiency collapse (POC)",
        "inverter_efficiency_falling": "Falling inverter efficiency trend (POC)",
        "solar_irradiance_low": "Low solar irradiance with stressed output (POC)",
        "solar_irradiance_critical_resource": (
            "Very low irradiance with stressed output (POC)"
        ),
        "wind_speed_elevated": "Elevated wind with stressed output (POC)",
        "wind_speed_extreme": "Extreme wind resource with stressed output (POC)",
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
) -> RenewablesConditionResult:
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
        inverter_online=metrics.get("inverter_online"),
    )
    computed = weighted_health(metrics, nominals=nominals, slopes=slopes)
    health = blend_health(previous_health, computed) if has_telemetry else previous_health
    return RenewablesConditionResult(
        asset_id=asset_id,
        utility_kind="renewables",
        zone_id=zone_id,
        asset_type=asset_type,
        condition=condition,
        health_score=health,
        alert_codes=alerts,
        drivers=drivers_from_alerts(alerts),
        evidence=evidence,
        evaluated_at=datetime.now(timezone.utc),
    )
