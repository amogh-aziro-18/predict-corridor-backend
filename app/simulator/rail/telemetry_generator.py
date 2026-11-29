"""Rail telemetry generator — continuous walks + sticky discrete FSMs.

POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED.
Clamps, dwells, and fault thresholds below are demo simulator parameters for
corridor parity — not RAMS / interlocking / traction-plant rules.

Optional weather bias (precip → siding occupancy; adverse code mild traction /
signalling stress) is applied when provided by the simulator layer.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from app.simulator.rail.scenarios import ZoneRailBehavior
from app.utilities.rail.metrics import ASSET_TYPE_METRICS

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
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
    "traction_load_pct",
    "voltage_kv",
    "substation_online",
    "siding_occupancy_pct",
)

CONTINUOUS_METRICS: frozenset[str] = frozenset(
    {
        "power_draw_kw",
        "traction_load_pct",
        "voltage_kv",
        "siding_occupancy_pct",
    }
)

DISCRETE_METRICS: frozenset[str] = frozenset(
    {"signal_ok", "interlocking_ok", "substation_online"}
)

# Simulator safety bounds — NOT CENELEC CERTIFIED.
_BOUNDS: dict[str, tuple[float, float]] = {
    "power_draw_kw": (0.0, 500.0),
    "signal_ok": (0.0, 1.0),
    "interlocking_ok": (0.0, 1.0),
    "traction_load_pct": (0.0, 100.0),
    "voltage_kv": (0.0, 40.0),
    "substation_online": (0.0, 1.0),
    "siding_occupancy_pct": (0.0, 100.0),
}


class DiscretePathState(StrEnum):
    """Sticky path for discrete 0/1 metrics — not a per-tick random flip."""

    OK = "ok"
    DEGRADED = "degraded"
    FAULT = "fault"
    RECOVERING = "recovering"


@dataclass(frozen=True)
class WeatherBias:
    """
    Mild Open-Meteo-derived multipliers/offsets (POC ASSUMPTION).

    ``siding_occupancy_boost`` — additive pull on siding_occupancy_pct under precip.
    ``signalling_stress`` — 0..1 extra intensity toward signal/interlocking FSM.
    ``power_factor`` — multiplicative bias on power_draw_kw (default 1.0).
    ``traction_load_boost`` — mild additive on traction_load_pct under adverse codes.
    """

    siding_occupancy_boost: float = 0.0
    signalling_stress: float = 0.0
    power_factor: float = 1.0
    traction_load_boost: float = 0.0
    source: str = "scenario_only"


@dataclass
class _DiscreteState:
    path: DiscretePathState = DiscretePathState.OK
    dwell_ticks: int = 0
    fault_consumed: bool = False


@dataclass
class _MetricWalk:
    values: dict[str, float] = field(default_factory=dict)


class RailTelemetryGenerator:
    """
    Produces slowly evolving Rail metric values.

    Continuous metrics use mean-reverting walks around seeded nominals.
    Discrete ``signal_ok`` / ``interlocking_ok`` / ``substation_online`` use sticky
    OK→DEGRADED→FAULT→RECOVERING→OK keyed by ``(asset_id, metric_key)``.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._walks: dict[str, _MetricWalk] = {}
        self._zone_intensity: dict[str, float] = {}
        self._discrete: dict[tuple[str, str], _DiscreteState] = {}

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

    def discrete_state(self, asset_id: str, metric_key: str) -> DiscretePathState:
        return self._discrete.setdefault(
            (asset_id, metric_key), _DiscreteState()
        ).path

    def tick_metrics(
        self,
        *,
        asset_id: str,
        asset_type: str,
        zone_id: str,
        behavior: ZoneRailBehavior,
        intensity: float,
        baselines: dict[str, float],
        weather_bias: WeatherBias | None = None,
    ) -> dict[str, float]:
        """
        Advance one asset one tick; return only that type's contract metrics.

        Discrete FSMs advance once per call for each discrete metric on the asset.
        """
        keys = list(ASSET_TYPE_METRICS.get(asset_type, []))
        walk = self._walks.setdefault(asset_id, _MetricWalk())
        bias = weather_bias or WeatherBias()
        out: dict[str, float] = {}

        signalling_intensity = min(
            1.0, float(intensity) + float(bias.signalling_stress)
        )

        for metric_key in keys:
            if metric_key not in DISCRETE_METRICS:
                continue
            dkey = (asset_id, metric_key)
            state = self._discrete.setdefault(dkey, _DiscreteState())
            # Signalling discretes get weather stress; substation uses scenario only.
            fsm_intensity = (
                signalling_intensity
                if metric_key in {"signal_ok", "interlocking_ok"}
                else intensity
            )
            if fsm_intensity < DEGRADE_ENTER_INTENSITY:
                state.fault_consumed = False
            self._advance_fsm(
                state,
                behavior=behavior,
                intensity=fsm_intensity,
                zone_id=zone_id,
            )
            value = (
                0.0
                if state.path
                in (DiscretePathState.FAULT, DiscretePathState.RECOVERING)
                else 1.0
            )
            out[metric_key] = value
            walk.values[metric_key] = value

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
                weather_bias=bias,
                asset_type=asset_type,
            )
            out[metric_key] = round(self._clamp(metric_key, value), 3)

        if "power_draw_kw" in out:
            out["power_draw_kw"] = round(
                self._clamp(
                    "power_draw_kw",
                    out["power_draw_kw"] * float(bias.power_factor),
                ),
                3,
            )
            walk.values["power_draw_kw"] = out["power_draw_kw"]

        # Offline signalling / substation collapses related continuous draws.
        if (
            out.get("signal_ok") == 0.0 or out.get("interlocking_ok") == 0.0
        ) and "power_draw_kw" in out:
            out["power_draw_kw"] = round(out["power_draw_kw"] * 0.35, 3)
            walk.values["power_draw_kw"] = out["power_draw_kw"]
        if out.get("substation_online") == 0.0:
            if "power_draw_kw" in out:
                out["power_draw_kw"] = 0.0
                walk.values["power_draw_kw"] = 0.0
            if "traction_load_pct" in out:
                out["traction_load_pct"] = round(out["traction_load_pct"] * 0.1, 3)
                walk.values["traction_load_pct"] = out["traction_load_pct"]
            if "voltage_kv" in out:
                out["voltage_kv"] = round(out["voltage_kv"] * 0.2, 3)
                walk.values["voltage_kv"] = out["voltage_kv"]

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
        behavior: ZoneRailBehavior,
        intensity: float,
        zone_id: str,
    ) -> None:
        if behavior == ZoneRailBehavior.NORMAL:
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
        behavior: ZoneRailBehavior,
        intensity: float,
        weather_bias: WeatherBias,
        asset_type: str,
    ) -> float:
        healthy = baseline
        if metric_key == "siding_occupancy_pct" and weather_bias.siding_occupancy_boost:
            healthy = min(
                100.0, baseline + float(weather_bias.siding_occupancy_boost)
            )
        if metric_key == "traction_load_pct" and weather_bias.traction_load_boost:
            healthy = min(100.0, baseline + float(weather_bias.traction_load_boost))

        base = walk.values.get(metric_key)
        if base is None:
            step = self._step(metric_key)
            base = healthy + self._rng.uniform(-step, step)

        step = self._step(metric_key)
        pull_strength = 0.04 if behavior == ZoneRailBehavior.NORMAL else 0.015
        pull = (healthy - base) * pull_strength
        noise = self._rng.uniform(-step, step)
        drift = self._scenario_drift(
            metric_key,
            behavior=behavior,
            intensity=intensity,
            asset_type=asset_type,
        )
        value = self._clamp(metric_key, base + noise + pull + drift)
        walk.values[metric_key] = value
        return value

    def _scenario_drift(
        self,
        metric_key: str,
        *,
        behavior: ZoneRailBehavior,
        intensity: float,
        asset_type: str,
    ) -> float:
        if behavior == ZoneRailBehavior.NORMAL or intensity <= 0:
            return 0.0
        strength = 1.0 if behavior == ZoneRailBehavior.DEGRADING else 1.75
        i = max(0.0, min(1.0, intensity)) * strength
        drifts = {
            "power_draw_kw": 0.9 * i if asset_type == "traction_substation" else 0.2 * i,
            "traction_load_pct": 0.55 * i,
            "voltage_kv": -0.08 * i,
            "siding_occupancy_pct": 0.6 * i,
        }
        return drifts.get(metric_key, 0.0)

    def _step(self, metric_key: str) -> float:
        return {
            "power_draw_kw": 1.5,
            "traction_load_pct": 0.4,
            "voltage_kv": 0.05,
            "siding_occupancy_pct": 0.45,
            "signal_ok": 0.0,
            "interlocking_ok": 0.0,
            "substation_online": 0.0,
        }.get(metric_key, 0.2)

    def _clamp(self, metric_key: str, value: float) -> float:
        low, high = _BOUNDS.get(metric_key, (None, None))
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return value
