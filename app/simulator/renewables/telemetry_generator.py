"""Renewables telemetry generator — continuous walks + sticky inverter FSM.

POC ASSUMPTION — NOT CERTIFIED PLANT METERING.
Clamps, dwells, and fault thresholds below are demo simulator parameters for
corridor parity — not plant metering or grid-code rules.

Optional weather bias (wind / precip / weather_code dampening) is applied as
mild multipliers when provided by the simulator layer. There is **no** satellite
irradiance product — solar irradiance dampening from precip/weather_code is a
POC ASSUMPTION only.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from app.simulator.renewables.scenarios import ZoneRenewablesBehavior
from app.utilities.renewables.metrics import ASSET_TYPE_METRICS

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
    "active_power_kw",
    "energy_today_kwh",
    "solar_irradiance_wm2",
    "wind_speed_ms",
    "inverter_efficiency_pct",
    "inverter_online",
)

CONTINUOUS_METRICS: frozenset[str] = frozenset(
    {
        "active_power_kw",
        "energy_today_kwh",
        "solar_irradiance_wm2",
        "wind_speed_ms",
        "inverter_efficiency_pct",
    }
)

# Simulator safety bounds — not plant metering standards.
_BOUNDS: dict[str, tuple[float, float]] = {
    "active_power_kw": (0.0, 1200.0),
    "energy_today_kwh": (0.0, 50_000.0),
    "solar_irradiance_wm2": (0.0, 1200.0),
    "wind_speed_ms": (0.0, 40.0),
    "inverter_efficiency_pct": (50.0, 100.0),
    "inverter_online": (0.0, 1.0),
}


class DiscretePathState(StrEnum):
    """Sticky path for inverter_online — not a per-tick random flip."""

    OK = "ok"
    DEGRADED = "degraded"
    FAULT = "fault"
    RECOVERING = "recovering"


@dataclass(frozen=True)
class WeatherBias:
    """
    Mild Open-Meteo-derived multipliers/offsets (POC ASSUMPTION).

    ``wind_speed_ms_target`` — optional soft pull for wind resource.
    ``solar_dampen`` — 0..1 factor applied to irradiance / solar power (1.0 = none).
    ``power_factor`` — multiplicative bias on active_power_kw (default 1.0).
    """

    wind_speed_ms_target: float | None = None
    solar_dampen: float = 1.0
    power_factor: float = 1.0
    source: str = "scenario_only"


@dataclass
class _DiscreteState:
    path: DiscretePathState = DiscretePathState.OK
    dwell_ticks: int = 0
    fault_consumed: bool = False


@dataclass
class _MetricWalk:
    values: dict[str, float] = field(default_factory=dict)


class RenewablesTelemetryGenerator:
    """
    Produces slowly evolving Renewables metric values.

    Continuous metrics use mean-reverting walks around seeded nominals.
    ``inverter_online`` uses sticky OK→DEGRADED→FAULT→RECOVERING→OK keyed by asset_id.
    ``energy_today_kwh`` ramps slowly upward (daily counter proxy — not billing-grade).
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._walks: dict[str, _MetricWalk] = {}
        self._zone_intensity: dict[str, float] = {}
        self._inverter: dict[str, _DiscreteState] = {}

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

    def inverter_state(self, asset_id: str) -> DiscretePathState:
        return self._inverter.setdefault(asset_id, _DiscreteState()).path

    def tick_metrics(
        self,
        *,
        asset_id: str,
        asset_type: str,
        zone_id: str,
        behavior: ZoneRenewablesBehavior,
        intensity: float,
        baselines: dict[str, float],
        weather_bias: WeatherBias | None = None,
    ) -> dict[str, float]:
        """
        Advance one asset one tick; return only that type's contract metrics.

        Discrete FSM advances once per call when the asset carries inverter_online.
        """
        keys = list(ASSET_TYPE_METRICS.get(asset_type, []))
        walk = self._walks.setdefault(asset_id, _MetricWalk())
        bias = weather_bias or WeatherBias()
        out: dict[str, float] = {}

        if intensity < DEGRADE_ENTER_INTENSITY and asset_id in self._inverter:
            self._inverter[asset_id].fault_consumed = False

        if "inverter_online" in keys:
            inv = self._inverter.setdefault(asset_id, _DiscreteState())
            self._advance_fsm(inv, behavior=behavior, intensity=intensity, zone_id=zone_id)
            out["inverter_online"] = (
                0.0
                if inv.path in (DiscretePathState.FAULT, DiscretePathState.RECOVERING)
                else 1.0
            )
            walk.values["inverter_online"] = out["inverter_online"]

        # Continuous (except energy) first so energy can use final active_power.
        for metric_key in keys:
            if metric_key not in CONTINUOUS_METRICS or metric_key == "energy_today_kwh":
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

        if "active_power_kw" in out:
            out["active_power_kw"] = round(
                self._clamp(
                    "active_power_kw",
                    out["active_power_kw"] * float(bias.power_factor),
                ),
                3,
            )
            walk.values["active_power_kw"] = out["active_power_kw"]

        # Offline inverter collapses output (telemetry honesty — not health write).
        if out.get("inverter_online") == 0.0 and "active_power_kw" in out:
            out["active_power_kw"] = 0.0
            walk.values["active_power_kw"] = 0.0

        if "energy_today_kwh" in keys:
            baseline = baselines.get("energy_today_kwh", 0.0)
            power_hint = (
                out.get("active_power_kw")
                or walk.values.get("active_power_kw")
                or baselines.get("active_power_kw", baseline)
            )
            value = self._next_energy(
                walk,
                baseline=baseline,
                behavior=behavior,
                intensity=intensity,
                power_hint=float(power_hint),
            )
            out["energy_today_kwh"] = round(self._clamp("energy_today_kwh", value), 3)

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
        behavior: ZoneRenewablesBehavior,
        intensity: float,
        zone_id: str,
    ) -> None:
        if behavior == ZoneRenewablesBehavior.NORMAL:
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

    def _next_energy(
        self,
        walk: _MetricWalk,
        *,
        baseline: float,
        behavior: ZoneRenewablesBehavior,
        intensity: float,
        power_hint: float,
    ) -> float:
        """Slow upward daily-counter proxy — not billing-grade kWh."""
        current = walk.values.get("energy_today_kwh")
        if current is None:
            current = max(0.0, baseline * 0.35)
        # ~5s tick equivalent energy: kW * hours
        tick_hours = 5.0 / 3600.0
        increment = max(0.0, float(power_hint)) * tick_hours
        if behavior != ZoneRenewablesBehavior.NORMAL and intensity > 0:
            increment *= max(0.4, 1.0 - 0.25 * intensity)
        value = current + increment + self._rng.uniform(0.0, 0.02)
        walk.values["energy_today_kwh"] = value
        return value

    def _next_continuous(
        self,
        walk: _MetricWalk,
        metric_key: str,
        *,
        baseline: float,
        behavior: ZoneRenewablesBehavior,
        intensity: float,
        weather_bias: WeatherBias,
        asset_type: str,
    ) -> float:
        healthy = baseline
        if (
            metric_key == "wind_speed_ms"
            and weather_bias.wind_speed_ms_target is not None
        ):
            # Mild pull toward Open-Meteo wind (km/h→m/s already converted upstream).
            healthy = 0.7 * baseline + 0.3 * float(weather_bias.wind_speed_ms_target)

        if metric_key == "solar_irradiance_wm2":
            healthy = baseline * max(0.15, min(1.0, float(weather_bias.solar_dampen)))

        base = walk.values.get(metric_key)
        if base is None:
            step = self._step(metric_key)
            base = healthy + self._rng.uniform(-step, step)

        step = self._step(metric_key)
        pull_strength = 0.04 if behavior == ZoneRenewablesBehavior.NORMAL else 0.015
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
        behavior: ZoneRenewablesBehavior,
        intensity: float,
        asset_type: str,
    ) -> float:
        if behavior == ZoneRenewablesBehavior.NORMAL or intensity <= 0:
            return 0.0
        strength = 1.0 if behavior == ZoneRenewablesBehavior.DEGRADING else 1.75
        i = max(0.0, min(1.0, intensity)) * strength
        # Degrading: generation/resource stress + efficiency drop.
        drifts = {
            "active_power_kw": -2.5 * i if asset_type != "inverter_station" else -4.0 * i,
            "solar_irradiance_wm2": -8.0 * i,
            "wind_speed_ms": 0.08 * i,  # gustier / stressed resource
            "inverter_efficiency_pct": -0.35 * i,
            "energy_today_kwh": 0.0,
        }
        return drifts.get(metric_key, 0.0)

    def _step(self, metric_key: str) -> float:
        return {
            "active_power_kw": 2.5,
            "energy_today_kwh": 0.5,
            "solar_irradiance_wm2": 12.0,
            "wind_speed_ms": 0.25,
            "inverter_efficiency_pct": 0.15,
            "inverter_online": 0.0,
        }.get(metric_key, 0.2)

    def _clamp(self, metric_key: str, value: float) -> float:
        low, high = _BOUNDS.get(metric_key, (None, None))
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return value
