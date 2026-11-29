"""Road telemetry generator — coupled traffic walks + sticky incident FSM.

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / HIGHWAY-DESIGN STANDARD.
Clamps, dwells, rush pressure, and incident lane cuts below are demo simulator
parameters for corridor parity — not LOS standards or design speeds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from app.simulator.road.scenarios import ZoneRoadBehavior

# ---------------------------------------------------------------------------
# Sticky incident FSM thresholds / dwells (POC ASSUMPTION)
# ---------------------------------------------------------------------------
# Intensity is accumulated 0→1 like Communications/Gas. Crossing these enters
# rush pressure / incident states.
PRESSURE_ENTER_INTENSITY = 0.35
INCIDENT_ENTER_INTENSITY = 0.82

# Minimum ticks spent in INCIDENT and RECOVERING to avoid 1→0→1 flapping.
MIN_INCIDENT_DWELL_TICKS = 4
MIN_RECOVER_DWELL_TICKS = 4

# Lane availability floor while an incident / lane restriction is active.
INCIDENT_LANE_AVAILABILITY = 0.40

# After recovery completes, zone intensity is pulled down so another incident
# cycle can re-arm gradually (edge-triggered, not instant re-incident).
POST_RECOVERY_INTENSITY = 0.20

SEGMENT_METRICS: tuple[str, ...] = (
    "avg_speed_kmh",
    "traffic_volume_vph",
    "congestion_index",
    "surface_condition_index",
    "lane_availability",
)

JUNCTION_METRICS: tuple[str, ...] = ("lane_availability",)

# Simulator safety bounds (R4) — not engineering standards.
_BOUNDS: dict[str, tuple[float, float]] = {
    "avg_speed_kmh": (5.0, 80.0),
    "traffic_volume_vph": (0.0, 3000.0),
    "congestion_index": (0.0, 1.0),
    "surface_condition_index": (0.0, 100.0),
    "lane_availability": (0.0, 1.0),
}


class TrafficPathState(StrEnum):
    """Sticky path state for traffic incidents — not an independent random boolean."""

    CLEAR = "clear"
    PRESSURE = "pressure"  # rush-hour style traffic pressure
    INCIDENT = "incident"  # sticky incident / lane restriction
    RECOVERING = "recovering"


@dataclass
class _AssetTrafficState:
    path: TrafficPathState = TrafficPathState.CLEAR
    dwell_ticks: int = 0
    frozen_lane: float | None = None
    # Edge-trigger latch: cleared when intensity falls below PRESSURE_ENTER.
    incident_consumed: bool = False


@dataclass
class _MetricWalk:
    values: dict[str, float] = field(default_factory=dict)


class RoadTelemetryGenerator:
    """
    Produces slowly evolving Road metric values with coupled traffic relationships.

    Continuous metrics use mean-reverting walks around seeded nominals.
    Incidents / lane restrictions are driven by a sticky
    CLEAR→PRESSURE→INCIDENT→RECOVERING→CLEAR machine keyed by asset_id.
    Surface condition changes slowly relative to traffic metrics.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._walks: dict[str, _MetricWalk] = {}
        self._zone_intensity: dict[str, float] = {}
        self._traffic: dict[str, _AssetTrafficState] = {}

    def zone_intensity(self, zone_id: str) -> float:
        return self._zone_intensity.get(zone_id, 0.0)

    def ramp_zone_intensity(self, zone_id: str, increment: float) -> float:
        if increment <= 0:
            self._zone_intensity.setdefault(zone_id, 0.0)
            return self._zone_intensity[zone_id]
        current = self._zone_intensity.get(zone_id, 0.28)
        next_i = min(1.0, current + increment)
        self._zone_intensity[zone_id] = next_i
        return next_i

    def set_zone_intensity(self, zone_id: str, intensity: float) -> None:
        """Test / recovery helper — clamp intensity into [0, 1]."""
        self._zone_intensity[zone_id] = max(0.0, min(1.0, intensity))

    def traffic_state(self, asset_id: str) -> TrafficPathState:
        return self._traffic.setdefault(asset_id, _AssetTrafficState()).path

    def tick_metrics(
        self,
        *,
        asset_id: str,
        asset_type: str,
        zone_id: str,
        behavior: ZoneRoadBehavior,
        intensity: float,
        baselines: dict[str, float],
    ) -> dict[str, float]:
        """
        Advance one asset one tick; return applicable metric values.

        FSM advances once per call (once per asset per simulator tick).
        """
        traffic = self._traffic.setdefault(asset_id, _AssetTrafficState())
        walk = self._walks.setdefault(asset_id, _MetricWalk())

        # Clear incident latch once intensity has cooled enough to re-arm.
        if intensity < PRESSURE_ENTER_INTENSITY:
            traffic.incident_consumed = False

        self._advance_fsm(traffic, behavior=behavior, intensity=intensity, zone_id=zone_id)

        if asset_type == "junction":
            return self._tick_junction(
                walk,
                traffic=traffic,
                behavior=behavior,
                intensity=intensity,
                baselines=baselines,
            )
        return self._tick_segment(
            walk,
            traffic=traffic,
            behavior=behavior,
            intensity=intensity,
            baselines=baselines,
        )

    def envelope(
        self,
        metric_key: str,
        *,
        unit: str,
        value: float,
    ) -> dict[str, Any]:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite telemetry value for {metric_key}: {value!r}")
        return {
            "value": float(value),
            "unit": unit,
            "quality": "good",
            "metric_key": metric_key,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

    def _tick_junction(
        self,
        walk: _MetricWalk,
        *,
        traffic: _AssetTrafficState,
        behavior: ZoneRoadBehavior,
        intensity: float,
        baselines: dict[str, float],
    ) -> dict[str, float]:
        nominal = baselines.get("lane_availability", 1.0)
        lane = self._next_continuous(
            walk,
            "lane_availability",
            baseline=nominal,
            behavior=behavior,
            intensity=intensity,
            traffic=traffic,
        )

        if traffic.path == TrafficPathState.INCIDENT:
            if traffic.frozen_lane is None:
                traffic.frozen_lane = INCIDENT_LANE_AVAILABILITY
            lane = traffic.frozen_lane
            walk.values["lane_availability"] = lane
        elif traffic.path == TrafficPathState.RECOVERING:
            progress = min(1.0, traffic.dwell_ticks / max(1, MIN_RECOVER_DWELL_TICKS))
            frozen = (
                traffic.frozen_lane
                if traffic.frozen_lane is not None
                else INCIDENT_LANE_AVAILABILITY
            )
            lane = frozen + (nominal - frozen) * progress
            walk.values["lane_availability"] = lane
        elif traffic.path == TrafficPathState.PRESSURE:
            # Mild capacity pressure — not a full lane cut.
            lane = min(lane, nominal - 0.05 * max(0.0, min(1.0, intensity)))
            walk.values["lane_availability"] = lane

        return {
            "lane_availability": round(self._clamp("lane_availability", lane), 3),
        }

    def _tick_segment(
        self,
        walk: _MetricWalk,
        *,
        traffic: _AssetTrafficState,
        behavior: ZoneRoadBehavior,
        intensity: float,
        baselines: dict[str, float],
    ) -> dict[str, float]:
        speed_n = baselines.get("avg_speed_kmh", 45.0)
        volume_n = baselines.get("traffic_volume_vph", 1000.0)
        cong_n = baselines.get("congestion_index", 0.3)
        surface_n = baselines.get("surface_condition_index", 85.0)
        lane_n = baselines.get("lane_availability", 1.0)

        volume = self._next_continuous(
            walk,
            "traffic_volume_vph",
            baseline=volume_n,
            behavior=behavior,
            intensity=intensity,
            traffic=traffic,
        )
        speed = self._next_continuous(
            walk,
            "avg_speed_kmh",
            baseline=speed_n,
            behavior=behavior,
            intensity=intensity,
            traffic=traffic,
        )
        surface = self._next_continuous(
            walk,
            "surface_condition_index",
            baseline=surface_n,
            behavior=behavior,
            intensity=intensity,
            traffic=traffic,
        )
        lane = self._next_continuous(
            walk,
            "lane_availability",
            baseline=lane_n,
            behavior=behavior,
            intensity=intensity,
            traffic=traffic,
        )

        if traffic.path == TrafficPathState.INCIDENT:
            if traffic.frozen_lane is None:
                traffic.frozen_lane = INCIDENT_LANE_AVAILABILITY
            lane = traffic.frozen_lane
            # Incident: capacity cut + slow crawl; volume remains elevated (queueing).
            speed = self._pull_toward(speed, max(8.0, speed_n * 0.22), rate=0.30)
            volume = self._pull_toward(volume, volume_n * 1.15, rate=0.15)
            walk.values["lane_availability"] = lane
            walk.values["avg_speed_kmh"] = speed
            walk.values["traffic_volume_vph"] = volume
        elif traffic.path == TrafficPathState.RECOVERING:
            progress = min(1.0, traffic.dwell_ticks / max(1, MIN_RECOVER_DWELL_TICKS))
            frozen = (
                traffic.frozen_lane
                if traffic.frozen_lane is not None
                else INCIDENT_LANE_AVAILABILITY
            )
            lane = frozen + (lane_n - frozen) * progress
            crawl = max(8.0, speed_n * 0.22)
            speed = crawl + (speed_n - crawl) * progress
            volume = volume + (volume_n - volume) * (0.10 + 0.25 * progress)
            walk.values["lane_availability"] = lane
            walk.values["avg_speed_kmh"] = speed
            walk.values["traffic_volume_vph"] = volume
        elif traffic.path == TrafficPathState.PRESSURE:
            # Rush-hour coupling: higher volume ↔ lower speed.
            i = max(0.0, min(1.0, intensity))
            volume = self._pull_toward(volume, volume_n * (1.0 + 0.35 * i), rate=0.12)
            speed = self._pull_toward(speed, speed_n * (1.0 - 0.30 * i), rate=0.12)
            walk.values["traffic_volume_vph"] = volume
            walk.values["avg_speed_kmh"] = speed

        # Derive congestion from speed / volume / lane — not an independent random walk.
        congestion = self._derive_congestion(
            speed=speed,
            speed_nominal=speed_n,
            volume=volume,
            volume_nominal=volume_n,
            lane=lane,
            congestion_nominal=cong_n,
        )
        walk.values["congestion_index"] = congestion
        walk.values["surface_condition_index"] = surface

        return {
            "avg_speed_kmh": round(self._clamp("avg_speed_kmh", speed), 3),
            "traffic_volume_vph": round(self._clamp("traffic_volume_vph", volume), 3),
            "congestion_index": round(self._clamp("congestion_index", congestion), 3),
            "surface_condition_index": round(
                self._clamp("surface_condition_index", surface), 3
            ),
            "lane_availability": round(self._clamp("lane_availability", lane), 3),
        }

    def _derive_congestion(
        self,
        *,
        speed: float,
        speed_nominal: float,
        volume: float,
        volume_nominal: float,
        lane: float,
        congestion_nominal: float,
    ) -> float:
        free = max(speed_nominal, 1.0)
        speed_pressure = max(0.0, 1.0 - (speed / free))
        vol_pressure = max(0.0, (volume - volume_nominal) / max(volume_nominal, 1.0))
        lane_penalty = max(0.0, 1.0 - lane)
        # Blend toward nominal so CLEAR traffic stays near seed congestion.
        raw = (
            congestion_nominal * 0.35
            + 0.40 * speed_pressure
            + 0.20 * min(1.0, vol_pressure)
            + 0.35 * lane_penalty
        )
        noise = self._rng.uniform(-0.01, 0.01)
        return raw + noise

    def _advance_fsm(
        self,
        traffic: _AssetTrafficState,
        *,
        behavior: ZoneRoadBehavior,
        intensity: float,
        zone_id: str,
    ) -> None:
        if behavior == ZoneRoadBehavior.NORMAL:
            # Normal zones never enter incidents; finish any in-flight recovery cleanly.
            if traffic.path != TrafficPathState.CLEAR:
                if traffic.path == TrafficPathState.RECOVERING:
                    traffic.dwell_ticks += 1
                    if traffic.dwell_ticks >= MIN_RECOVER_DWELL_TICKS:
                        traffic.path = TrafficPathState.CLEAR
                        traffic.dwell_ticks = 0
                        traffic.frozen_lane = None
                elif traffic.path == TrafficPathState.INCIDENT:
                    traffic.dwell_ticks += 1
                    if traffic.dwell_ticks >= MIN_INCIDENT_DWELL_TICKS:
                        traffic.path = TrafficPathState.RECOVERING
                        traffic.dwell_ticks = 0
                else:
                    traffic.path = TrafficPathState.CLEAR
                    traffic.dwell_ticks = 0
                    traffic.frozen_lane = None
            else:
                traffic.path = TrafficPathState.CLEAR
                traffic.dwell_ticks = 0
            return

        if traffic.path == TrafficPathState.CLEAR:
            if intensity >= INCIDENT_ENTER_INTENSITY and not traffic.incident_consumed:
                traffic.path = TrafficPathState.INCIDENT
                traffic.dwell_ticks = 0
                traffic.incident_consumed = True
            elif intensity >= PRESSURE_ENTER_INTENSITY:
                traffic.path = TrafficPathState.PRESSURE
                traffic.dwell_ticks = 0
            return

        if traffic.path == TrafficPathState.PRESSURE:
            if intensity >= INCIDENT_ENTER_INTENSITY and not traffic.incident_consumed:
                traffic.path = TrafficPathState.INCIDENT
                traffic.dwell_ticks = 0
                traffic.incident_consumed = True
            elif intensity < PRESSURE_ENTER_INTENSITY:
                traffic.path = TrafficPathState.CLEAR
                traffic.dwell_ticks = 0
            return

        if traffic.path == TrafficPathState.INCIDENT:
            traffic.dwell_ticks += 1
            if traffic.dwell_ticks >= MIN_INCIDENT_DWELL_TICKS:
                traffic.path = TrafficPathState.RECOVERING
                traffic.dwell_ticks = 0
            return

        if traffic.path == TrafficPathState.RECOVERING:
            traffic.dwell_ticks += 1
            if traffic.dwell_ticks >= MIN_RECOVER_DWELL_TICKS:
                traffic.path = TrafficPathState.CLEAR
                traffic.dwell_ticks = 0
                traffic.frozen_lane = None
                self._zone_intensity[zone_id] = min(
                    self._zone_intensity.get(zone_id, intensity),
                    POST_RECOVERY_INTENSITY,
                )

    def _next_continuous(
        self,
        walk: _MetricWalk,
        metric_key: str,
        *,
        baseline: float,
        behavior: ZoneRoadBehavior,
        intensity: float,
        traffic: _AssetTrafficState,
    ) -> float:
        del traffic  # path-specific overrides applied by callers
        healthy = baseline
        base = walk.values.get(metric_key)
        if base is None:
            step = self._step(metric_key)
            base = healthy + self._rng.uniform(-step, step)

        step = self._step(metric_key)
        pull_strength = 0.04 if behavior == ZoneRoadBehavior.NORMAL else 0.015
        pull = (healthy - base) * pull_strength
        noise = self._rng.uniform(-step, step)
        drift = self._scenario_drift(metric_key, behavior=behavior, intensity=intensity)
        value = self._clamp(metric_key, base + noise + pull + drift)
        walk.values[metric_key] = value
        return value

    @staticmethod
    def _pull_toward(current: float, target: float, *, rate: float) -> float:
        return current + (target - current) * rate

    def _scenario_drift(
        self,
        metric_key: str,
        *,
        behavior: ZoneRoadBehavior,
        intensity: float,
    ) -> float:
        if behavior == ZoneRoadBehavior.NORMAL or intensity <= 0:
            return 0.0
        strength = 1.0 if behavior == ZoneRoadBehavior.DEGRADING else 1.75
        i = max(0.0, min(1.0, intensity)) * strength
        # As intensity rises: volume↑, speed↓, lanes mild↓, surface slowly↓.
        # congestion_index is derived — not drifted independently.
        drifts = {
            "traffic_volume_vph": 18.0 * i,
            "avg_speed_kmh": -0.55 * i,
            "lane_availability": -0.008 * i,
            "surface_condition_index": -0.12 * i,
        }
        return drifts.get(metric_key, 0.0)

    def _step(self, metric_key: str) -> float:
        # Surface steps are intentionally small (slow-changing pavement).
        return {
            "avg_speed_kmh": 0.45,
            "traffic_volume_vph": 12.0,
            "congestion_index": 0.01,
            "surface_condition_index": 0.08,
            "lane_availability": 0.005,
        }.get(metric_key, 0.2)

    def _clamp(self, metric_key: str, value: float) -> float:
        bounds = _BOUNDS.get(metric_key)
        if bounds is None:
            return value
        low, high = bounds
        return max(low, min(high, value))
