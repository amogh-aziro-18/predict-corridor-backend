"""Road live condition assessment — rule-based, telemetry-driven.

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / HIGHWAY-DESIGN STANDARD.

Threshold provenance (Phase R3):
- Absolute bands for congestion_index, avg_speed_kmh, surface_condition_index,
  and lane_availability are initial POC assumptions sized for the Road MVP demo.
- traffic_volume_vph is contextual only: persisted and catalogued, but never
  produces finding codes and never counts as usable health telemetry alone.
- Junction assets evaluate only lane_availability (ASSET_TYPE_METRICS filter).
- Missing metrics that are not applicable to the asset type are ignored.
- Empty usable (health-assessment) metrics → unavailable (never healthy).

Condition is derived ONLY from telemetry values. Zone ID / asset ID are NEVER
used as decision inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.utilities.road import metrics as road_metrics

# --- Congestion index (0-1) — higher is worse — POC ASSUMPTION ---
CONGESTION_WARN = 0.55
CONGESTION_HIGH = 0.75
CONGESTION_CRITICAL = 0.90

# --- Average speed (km/h) — lower is worse — POC ASSUMPTION ---
SPEED_WARN = 35.0
SPEED_HIGH = 20.0
SPEED_CRITICAL = 10.0

# --- Surface condition index (0-100) — lower is worse — POC ASSUMPTION ---
SURFACE_WARN = 60.0
SURFACE_HIGH = 40.0
SURFACE_CRITICAL = 25.0

# --- Lane availability (0-1) — lower is worse — POC ASSUMPTION ---
LANE_WARN = 0.70
LANE_HIGH = 0.50
LANE_CRITICAL = 0.30

# Metrics that participate in condition / weighted health.
# traffic_volume_vph remains a valid Road metric but is contextual-only here.
HEALTH_ASSESSMENT_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "avg_speed_kmh",
        "congestion_index",
        "surface_condition_index",
        "lane_availability",
    }
)


@dataclass(frozen=True)
class MetricEvidence:
    metric_key: str
    latest: float | None
    mean: float | None = None
    slope: float | None = None


@dataclass
class RoadConditionResult:
    """Explainable per-asset condition from Road telemetry (not ML)."""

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


def evaluate_alerts(
    metrics: dict[str, float],
    *,
    slopes: dict[str, float] | None = None,
    asset_type: str = "",
    nominals: dict[str, float] | None = None,
) -> list[str]:
    """
    Return Road finding codes from latest metrics.

    ``traffic_volume_vph`` is intentionally ignored (contextual only).
    ``asset_type`` / ``nominals`` / ``slopes`` accepted for API parity; absolute
    bands do not currently use slopes or nominals for finding codes.
    Missing metrics are ignored (not treated as failures).
    """
    del slopes, nominals  # reserved for future trend/relative rules
    applicable = set(
        road_metrics.ASSET_TYPE_METRICS.get(
            asset_type, list(road_metrics.ROAD_METRICS.keys())
        )
    )
    alerts: list[str] = []

    if "congestion_index" in applicable:
        congestion = metrics.get("congestion_index")
        if congestion is not None:
            if congestion >= CONGESTION_CRITICAL:
                alerts.append("congestion_critical")
            elif congestion >= CONGESTION_HIGH:
                alerts.append("congestion_high")
            elif congestion >= CONGESTION_WARN:
                alerts.append("congestion_elevated")

    if "avg_speed_kmh" in applicable:
        speed = metrics.get("avg_speed_kmh")
        if speed is not None:
            if speed <= SPEED_CRITICAL:
                alerts.append("avg_speed_critical")
            elif speed <= SPEED_HIGH:
                alerts.append("avg_speed_high")
            elif speed <= SPEED_WARN:
                alerts.append("avg_speed_elevated")

    if "surface_condition_index" in applicable:
        surface = metrics.get("surface_condition_index")
        if surface is not None:
            if surface <= SURFACE_CRITICAL:
                alerts.append("surface_condition_critical")
            elif surface <= SURFACE_HIGH:
                alerts.append("surface_condition_high")
            elif surface <= SURFACE_WARN:
                alerts.append("surface_condition_elevated")

    if "lane_availability" in applicable:
        lanes = metrics.get("lane_availability")
        if lanes is not None:
            if lanes <= LANE_CRITICAL:
                alerts.append("lane_availability_critical")
            elif lanes <= LANE_HIGH:
                alerts.append("lane_availability_high")
            elif lanes <= LANE_WARN:
                alerts.append("lane_availability_elevated")

    # traffic_volume_vph: contextual only — no finding codes.
    return alerts


def condition_from_alerts(alerts: list[str], *, has_telemetry: bool) -> str:
    """
    Deterministic precedence:

    1. no usable telemetry → unavailable
    2. any critical → critical
    3. any high → high_risk
    4. any elevated/warning → warning
    5. healthy
    """
    if not has_telemetry:
        return "unavailable"

    critical = {
        "congestion_critical",
        "avg_speed_critical",
        "surface_condition_critical",
        "lane_availability_critical",
    }
    high = {
        "congestion_high",
        "avg_speed_high",
        "surface_condition_high",
        "lane_availability_high",
    }
    warning = {
        "congestion_elevated",
        "avg_speed_elevated",
        "surface_condition_elevated",
        "lane_availability_elevated",
    }
    if any(c in critical for c in alerts):
        return "critical"
    if any(c in high for c in alerts):
        return "high_risk"
    if any(c in warning for c in alerts):
        return "warning"
    return "healthy"


def status_from_condition(condition: str, *, current: str = "operational") -> str:
    """Repository-compatible status mapping (Communications / Gas / Power parity)."""
    if current == "maintenance":
        return "maintenance"
    if condition == "critical":
        return "degraded"
    if condition in {"high_risk", "warning"}:
        return "degraded"
    if condition == "unavailable":
        # Authoritative condition lives in profile.condition — do not invent status.
        return current
    return "operational"


def score_congestion(value: float | None) -> float | None:
    if value is None:
        return None
    if value < CONGESTION_WARN:
        return 100.0
    if value < CONGESTION_HIGH:
        return _clamp(100.0 - (value - CONGESTION_WARN) * 100.0)
    if value < CONGESTION_CRITICAL:
        return _clamp(70.0 - (value - CONGESTION_HIGH) * 150.0)
    return _clamp(40.0 - (value - CONGESTION_CRITICAL) * 200.0)


def score_avg_speed(value: float | None) -> float | None:
    if value is None:
        return None
    if value > SPEED_WARN:
        return 100.0
    if value > SPEED_HIGH:
        return _clamp(100.0 - (SPEED_WARN - value) * 2.0)
    if value > SPEED_CRITICAL:
        return _clamp(70.0 - (SPEED_HIGH - value) * 3.0)
    return _clamp(35.0 - (SPEED_CRITICAL - value) * 2.0)


def score_surface(value: float | None) -> float | None:
    if value is None:
        return None
    if value > SURFACE_WARN:
        return 100.0
    if value > SURFACE_HIGH:
        return _clamp(100.0 - (SURFACE_WARN - value) * 1.5)
    if value > SURFACE_CRITICAL:
        return _clamp(70.0 - (SURFACE_HIGH - value) * 2.0)
    return _clamp(35.0 - (SURFACE_CRITICAL - value) * 1.5)


def score_lane_availability(value: float | None) -> float | None:
    if value is None:
        return None
    if value > LANE_WARN:
        return 100.0
    if value > LANE_HIGH:
        return _clamp(100.0 - (LANE_WARN - value) * 150.0)
    if value > LANE_CRITICAL:
        return _clamp(70.0 - (LANE_HIGH - value) * 150.0)
    return _clamp(35.0 - (LANE_CRITICAL - value) * 100.0)


def weighted_health(
    metrics: dict[str, float],
    *,
    asset_type: str = "",
    nominals: dict[str, float] | None = None,
    slopes: dict[str, float] | None = None,
) -> float:
    """
    Operational health score (0–100) from absolute POC bands.

    Transparent rule-based operational score — not an ML prediction.
    traffic_volume_vph is excluded from scoring (contextual only).
    """
    del nominals, slopes
    applicable = set(
        road_metrics.ASSET_TYPE_METRICS.get(
            asset_type, list(road_metrics.ROAD_METRICS.keys())
        )
    ) & HEALTH_ASSESSMENT_METRIC_KEYS
    components: list[tuple[float, float]] = []

    if "congestion_index" in applicable:
        s = score_congestion(metrics.get("congestion_index"))
        if s is not None:
            components.append((0.30, s))

    if "avg_speed_kmh" in applicable:
        s = score_avg_speed(metrics.get("avg_speed_kmh"))
        if s is not None:
            components.append((0.30, s))

    if "surface_condition_index" in applicable:
        s = score_surface(metrics.get("surface_condition_index"))
        if s is not None:
            components.append((0.20, s))

    if "lane_availability" in applicable:
        s = score_lane_availability(metrics.get("lane_availability"))
        if s is not None:
            # Junctions: only this component; segments: share weight with others.
            weight = 1.0 if applicable == {"lane_availability"} else 0.20
            components.append((weight, s))

    if not components:
        return 90.0

    weight_sum = sum(w for w, _ in components)
    score = sum(w * s for w, s in components) / weight_sum
    return round(_clamp(score), 1)


def blend_health(previous: float, computed: float, *, alpha: float = 0.35) -> float:
    return round(previous * (1.0 - alpha) + computed * alpha, 1)


def drivers_from_alerts(alerts: list[str]) -> list[str]:
    labels = {
        "congestion_elevated": "Elevated congestion index (POC)",
        "congestion_high": "High congestion index (POC)",
        "congestion_critical": "Critical congestion index (POC)",
        "avg_speed_elevated": "Low average speed — warning band (POC)",
        "avg_speed_high": "Low average speed — high band (POC)",
        "avg_speed_critical": "Low average speed — critical band (POC)",
        "surface_condition_elevated": "Degraded surface condition — warning (POC)",
        "surface_condition_high": "Degraded surface condition — high (POC)",
        "surface_condition_critical": "Degraded surface condition — critical (POC)",
        "lane_availability_elevated": "Reduced lane availability — warning (POC)",
        "lane_availability_high": "Reduced lane availability — high (POC)",
        "lane_availability_critical": "Reduced lane availability — critical (POC)",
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
) -> RoadConditionResult:
    """
    Full rule-based assessment with optional temporal series per metric.

    ``zone_id`` is recorded for provenance only — never used in threshold logic.
    Metrics are filtered to ASSET_TYPE_METRICS for the asset type.
    ``traffic_volume_vph`` may appear in evidence but does not count as usable
    health telemetry by itself.
    """
    series_by_metric = series_by_metric or {}
    nominals = nominals or {}
    applicable = list(
        road_metrics.ASSET_TYPE_METRICS.get(
            asset_type, list(road_metrics.ROAD_METRICS.keys())
        )
    )
    filtered = {k: v for k, v in metrics.items() if k in applicable}
    assessment = {
        k: v for k, v in filtered.items() if k in HEALTH_ASSESSMENT_METRIC_KEYS
    }

    slopes: dict[str, float] = {}
    evidence: list[MetricEvidence] = []
    for key, values in series_by_metric.items():
        if key not in applicable:
            continue
        latest, mean, slope = summarize_series(values)
        if slope is not None and key in HEALTH_ASSESSMENT_METRIC_KEYS:
            slopes[key] = slope
        evidence.append(MetricEvidence(metric_key=key, latest=latest, mean=mean, slope=slope))
    for key, value in filtered.items():
        if not any(e.metric_key == key for e in evidence):
            evidence.append(MetricEvidence(metric_key=key, latest=value, mean=value, slope=0.0))

    alerts = evaluate_alerts(
        assessment,
        slopes=slopes,
        asset_type=asset_type,
        nominals=nominals,
    )
    has_telemetry = bool(assessment)
    condition = condition_from_alerts(alerts, has_telemetry=has_telemetry)
    computed = weighted_health(
        assessment, asset_type=asset_type, nominals=nominals, slopes=slopes
    )
    health = blend_health(previous_health, computed) if has_telemetry else previous_health
    return RoadConditionResult(
        asset_id=asset_id,
        utility_kind="road",
        zone_id=zone_id,
        asset_type=asset_type,
        condition=condition,
        health_score=health,
        alert_codes=alerts,
        drivers=drivers_from_alerts(alerts),
        evidence=evidence,
        evaluated_at=datetime.now(timezone.utc),
    )
