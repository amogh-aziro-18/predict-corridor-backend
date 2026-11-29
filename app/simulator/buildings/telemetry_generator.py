"""Buildings telemetry generator — continuous walks + sticky discrete FSMs.

POC ASSUMPTION — NOT BMS / LIFE-SAFETY / FACILITIES ENGINEERING STANDARD.
Clamps, dwells, and fault thresholds below are demo simulator parameters for
corridor parity — not comfort setpoints or fire-code rules.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from app.simulator.buildings.scenarios import ZoneBuildingsBehavior
from app.utilities.buildings.metrics import ASSET_TYPE_METRICS

# ---------------------------------------------------------------------------
# Sticky discrete FSM thresholds / dwells (POC ASSUMPTION)
# ---------------------------------------------------------------------------
DEGRADE_ENTER_INTENSITY = 0.35
FAULT_ENTER_INTENSITY = 0.82

MIN_FAULT_DWELL_TICKS = 4
MIN_RECOVER_DWELL_TICKS = 4

POST_RECOVERY_INTENSITY = 0.20

# Catalog keys (emit only the subset for each asset type).
CATALOG_METRICS: tuple[str, ...] = (
    "space_temp_c",
    "hvac_load_pct",
    "power_draw_kw",
    "fire_panel_ok",
    "service_up",
)

CONTINUOUS_METRICS: frozenset[str] = frozenset(
    {"space_temp_c", "hvac_load_pct", "power_draw_kw"}
)

# Simulator safety bounds — not BMS standards.
_BOUNDS: dict[str, tuple[float, float]] = {
    "space_temp_c": (10.0, 45.0),
    "hvac_load_pct": (0.0, 100.0),
    "power_draw_kw": (0.1, 400.0),
    "fire_panel_ok": (0.0, 1.0),
    "service_up": (0.0, 1.0),
}


class DiscretePathState(StrEnum):
    """Sticky path for fire_panel_ok / service_up — not a per-tick random flip."""

    OK = "ok"
    DEGRADED = "degraded"
    FAULT = "fault"
    RECOVERING = "recovering"


@dataclass
class _DiscreteState:
    path: DiscretePathState = DiscretePathState.OK
    dwell_ticks: int = 0
    fault_consumed: bool = False


@dataclass
class _MetricWalk:
    values: dict[str, float] = field(default_factory=dict)


class BuildingsTelemetryGenerator:
    """
    Produces slowly evolving Buildings metric values.

    Continuous metrics use mean-reverting walks around seeded nominals.
    ``fire_panel_ok`` and ``service_up`` use sticky OK→DEGRADED→FAULT→RECOVERING→OK
    machines keyed by asset_id — never flipped randomly each tick.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._walks: dict[str, _MetricWalk] = {}
        self._zone_intensity: dict[str, float] = {}
        self._fire: dict[str, _DiscreteState] = {}
        self._service: dict[str, _DiscreteState] = {}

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

    def fire_state(self, asset_id: str) -> DiscretePathState:
        return self._fire.setdefault(asset_id, _DiscreteState()).path

    def service_state(self, asset_id: str) -> DiscretePathState:
        return self._service.setdefault(asset_id, _DiscreteState()).path

    def tick_metrics(
        self,
        *,
        asset_id: str,
        asset_type: str,
        zone_id: str,
        behavior: ZoneBuildingsBehavior,
        intensity: float,
        baselines: dict[str, float],
    ) -> dict[str, float]:
        """
        Advance one asset one tick; return only that type's contract metrics.

        Discrete FSMs advance once per call when the asset carries that metric.
        """
        keys = list(ASSET_TYPE_METRICS.get(asset_type, []))
        walk = self._walks.setdefault(asset_id, _MetricWalk())
        out: dict[str, float] = {}

        if intensity < DEGRADE_ENTER_INTENSITY:
            if asset_id in self._fire:
                self._fire[asset_id].fault_consumed = False
            if asset_id in self._service:
                self._service[asset_id].fault_consumed = False

        if "fire_panel_ok" in keys:
            fire = self._fire.setdefault(asset_id, _DiscreteState())
            self._advance_fsm(fire, behavior=behavior, intensity=intensity, zone_id=zone_id)
            out["fire_panel_ok"] = (
                0.0
                if fire.path in (DiscretePathState.FAULT, DiscretePathState.RECOVERING)
                else 1.0
            )
            walk.values["fire_panel_ok"] = out["fire_panel_ok"]

        if "service_up" in keys:
            service = self._service.setdefault(asset_id, _DiscreteState())
            self._advance_fsm(
                service, behavior=behavior, intensity=intensity, zone_id=zone_id
            )
            out["service_up"] = (
                0.0
                if service.path in (DiscretePathState.FAULT, DiscretePathState.RECOVERING)
                else 1.0
            )
            walk.values["service_up"] = out["service_up"]

        for metric_key in keys:
            if metric_key not in CONTINUOUS_METRICS:
                continue
            baseline = baselines.get(metric_key, 0.0)
            value = self._next_continuous(
                walk,
                metric_key,
                baseline=baseline,
                behavior=behavior,
                intensity=intensity,
            )
            out[metric_key] = round(self._clamp(metric_key, value), 3)

        return out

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

    def _advance_fsm(
        self,
        state: _DiscreteState,
        *,
        behavior: ZoneBuildingsBehavior,
        intensity: float,
        zone_id: str,
    ) -> None:
        if behavior == ZoneBuildingsBehavior.NORMAL:
            if state.path != DiscretePathState.OK:
                if state.path == DiscretePathState.RECOVERING:
                    state.dwell_ticks += 1
                    if state.dwell_ticks >= MIN_RECOVER_DWELL_TICKS:
                        state.path = DiscretePathState.OK
                        state.dwell_ticks = 0
                elif state.path == DiscretePathState.FAULT:
                    state.dwell_ticks += 1
                    if state.dwell_ticks >= MIN_FAULT_DWELL_TICKS:
                        state.path = DiscretePathState.RECOVERING
                        state.dwell_ticks = 0
                else:
                    state.path = DiscretePathState.OK
                    state.dwell_ticks = 0
            else:
                state.path = DiscretePathState.OK
                state.dwell_ticks = 0
            return

        if state.path == DiscretePathState.OK:
            if intensity >= FAULT_ENTER_INTENSITY and not state.fault_consumed:
                state.path = DiscretePathState.FAULT
                state.dwell_ticks = 0
                state.fault_consumed = True
            elif intensity >= DEGRADE_ENTER_INTENSITY:
                state.path = DiscretePathState.DEGRADED
                state.dwell_ticks = 0
            return

        if state.path == DiscretePathState.DEGRADED:
            if intensity >= FAULT_ENTER_INTENSITY and not state.fault_consumed:
                state.path = DiscretePathState.FAULT
                state.dwell_ticks = 0
                state.fault_consumed = True
            elif intensity < DEGRADE_ENTER_INTENSITY:
                state.path = DiscretePathState.OK
                state.dwell_ticks = 0
            return

        if state.path == DiscretePathState.FAULT:
            state.dwell_ticks += 1
            if state.dwell_ticks >= MIN_FAULT_DWELL_TICKS:
                state.path = DiscretePathState.RECOVERING
                state.dwell_ticks = 0
            return

        if state.path == DiscretePathState.RECOVERING:
            state.dwell_ticks += 1
            if state.dwell_ticks >= MIN_RECOVER_DWELL_TICKS:
                state.path = DiscretePathState.OK
                state.dwell_ticks = 0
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
        behavior: ZoneBuildingsBehavior,
        intensity: float,
    ) -> float:
        healthy = baseline
        base = walk.values.get(metric_key)
        if base is None:
            step = self._step(metric_key)
            base = healthy + self._rng.uniform(-step, step)

        step = self._step(metric_key)
        pull_strength = 0.04 if behavior == ZoneBuildingsBehavior.NORMAL else 0.015
        pull = (healthy - base) * pull_strength
        noise = self._rng.uniform(-step, step)
        drift = self._scenario_drift(metric_key, behavior=behavior, intensity=intensity)
        value = self._clamp(metric_key, base + noise + pull + drift)
        walk.values[metric_key] = value
        return value

    def _scenario_drift(
        self,
        metric_key: str,
        *,
        behavior: ZoneBuildingsBehavior,
        intensity: float,
    ) -> float:
        if behavior == ZoneBuildingsBehavior.NORMAL or intensity <= 0:
            return 0.0
        strength = 1.0 if behavior == ZoneBuildingsBehavior.DEGRADING else 1.75
        i = max(0.0, min(1.0, intensity)) * strength
        # As intensity rises: temp↑, HVAC load↑, power↑. Discrete metrics are FSM-owned.
        drifts = {
            "space_temp_c": 0.28 * i,
            "hvac_load_pct": 0.55 * i,
            "power_draw_kw": 1.2 * i,
        }
        return drifts.get(metric_key, 0.0)

    def _step(self, metric_key: str) -> float:
        return {
            "space_temp_c": 0.20,
            "hvac_load_pct": 0.40,
            "power_draw_kw": 0.80,
            "fire_panel_ok": 0.0,
            "service_up": 0.0,
        }.get(metric_key, 0.2)

    def _clamp(self, metric_key: str, value: float) -> float:
        low, high = _BOUNDS.get(metric_key, (None, None))
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return value
