"""Renewables asset simulator — continuous telemetry for seeded Renewables assets.

Optional Open-Meteo soft-fetch modulates resource/power metrics only.
Provider down → scenario-only (structured log; never fabricate “live weather”).
Weather must not write asset.health / condition / status (U2.4 owns health).

Irradiance mapping (module docstring honesty):
  Open-Meteo does not expose a satellite irradiance product. Solar dampening uses
  mild precipitation_mm + adverse weather_code factors as a **POC ASSUMPTION** —
  not certified plant irradiance. Wind uses wind_speed_kmh → m/s soft pull.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

from sqlalchemy.orm import Session, attributes

from app.api.schemas.telemetry import TelemetryEnvelope
from app.core.config import Settings, get_settings
from app.core.errors import WeatherUnavailableError
from app.core.logging import get_logger
from app.db.session import SessionLocal
from app.domain.repositories import AssetRepository, SensorRepository
from app.ingestion.mqtt.topics import topic_config_from_settings
from app.services.telemetry_service import TelemetryService
from app.services.weather_service import WeatherService
from app.simulator.publishers.mqtt_publisher import MqttPublisher
from app.simulator.renewables.scenarios import (
    RenewablesScenarioMode,
    degradation_increment,
    resolve_zone_behavior,
)
from app.simulator.renewables.telemetry_generator import (
    RenewablesTelemetryGenerator,
    WeatherBias,
)
from app.utilities.renewables import metrics as renewables_metrics

logger = get_logger(__name__)

# Nominal profile keys seeded in U2.2 — do not invent a second baseline set.
_NOMINAL_BY_METRIC: dict[str, str] = {
    "active_power_kw": "nominal_active_power_kw",
    "energy_today_kwh": "nominal_energy_today_kwh",
    "solar_irradiance_wm2": "nominal_solar_irradiance_wm2",
    "wind_speed_ms": "nominal_wind_speed_ms",
    "inverter_efficiency_pct": "nominal_inverter_efficiency_pct",
}

# Fallback only if profile nominals are missing (should not happen after U2.2 seed).
_DEFAULT_BASELINES: dict[str, dict[str, float]] = {
    "solar_array": {
        "active_power_kw": 240.0,
        "energy_today_kwh": 1100.0,
        "solar_irradiance_wm2": 750.0,
    },
    "wind_turbine": {
        "active_power_kw": 480.0,
        "energy_today_kwh": 2200.0,
        "wind_speed_ms": 8.5,
    },
    "inverter_station": {
        "active_power_kw": 730.0,
        "inverter_efficiency_pct": 95.0,
    },
}

# WMO codes commonly treated as overcast / precip / storm for mild solar dampening.
_ADVERSE_WEATHER_CODES = frozenset(
    {
        45,
        48,
        51,
        53,
        55,
        56,
        57,
        61,
        63,
        65,
        66,
        67,
        71,
        73,
        75,
        77,
        80,
        81,
        82,
        85,
        86,
        95,
        96,
        99,
    }
)


class RenewablesAssetSimulator:
    """
    Iterates Renewables assets/sensors and yields MQTT topic + JSON payload pairs.

    ``run_continuous`` persists every reading (direct DB) or publishes to MQTT
    when ``MQTT_ENABLED=true``. Does **not** invoke condition/health evaluation (U2.4).
    """

    def __init__(
        self,
        db: Session,
        *,
        seed: int | None = 42,
        mode: RenewablesScenarioMode = RenewablesScenarioMode.MIXED,
        weather_enabled: bool = True,
    ) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._sensors = SensorRepository(db)
        self._generator = RenewablesTelemetryGenerator(seed=seed)
        self._mode = mode
        self._topics = topic_config_from_settings(get_settings())
        self._weather_enabled = weather_enabled
        self._weather_bias_by_zone: dict[str, WeatherBias] = {}

    @property
    def mode(self) -> RenewablesScenarioMode:
        return self._mode

    @property
    def generator(self) -> RenewablesTelemetryGenerator:
        return self._generator

    def ramp_scenarios(self) -> None:
        """Advance degrading-zone intensity once per tick (temporal progression)."""
        seen: set[str] = set()
        for asset in self._assets.list(utility_kind="renewables"):
            zone_id = asset.zone_id
            if zone_id in seen:
                continue
            seen.add(zone_id)
            behavior = resolve_zone_behavior(self._mode, zone_id)
            self._generator.ramp_zone_intensity(zone_id, degradation_increment(behavior))

    def refresh_weather_bias(self) -> None:
        """
        Soft-fetch Open-Meteo via WeatherService once per tick.

        On timeout/error: clear to scenario-only bias and log clearly.
        Never claims live weather when the provider is down.
        """
        self._weather_bias_by_zone.clear()
        if not self._weather_enabled:
            return

        zones = {a.zone_id for a in self._assets.list(utility_kind="renewables")}
        weather = WeatherService(self._db)
        for zone_id in sorted(zones):
            try:
                current = weather.get_current(zone_id=zone_id)
                bias = _bias_from_current(current)
                self._weather_bias_by_zone[zone_id] = bias
                logger.info(
                    "Renewables weather bias zone=%s source=open_meteo "
                    "wind_kmh=%.1f precip_mm=%.2f weather_code=%s "
                    "solar_dampen=%.3f power_factor=%.3f",
                    zone_id,
                    float(current.wind_speed_kmh),
                    float(current.precipitation_mm),
                    int(current.weather_code),
                    bias.solar_dampen,
                    bias.power_factor,
                )
            except (WeatherUnavailableError, Exception) as exc:
                # Honest fallback — scenario-only; do not fabricate live weather.
                self._weather_bias_by_zone[zone_id] = WeatherBias(source="scenario_only")
                logger.warning(
                    "Renewables weather provider unavailable zone=%s — "
                    "scenario-only telemetry (no live-weather claim): %s",
                    zone_id,
                    exc,
                )

    def iter_messages(self) -> Iterator[tuple[str, dict[str, Any], str, str]]:
        """Yield ``(topic, payload, asset_id, utility_kind)``."""
        assets = self._assets.list(utility_kind="renewables")
        for asset in assets:
            profile = dict(asset.profile or {})
            metric_defs = renewables_metrics.metrics_for_asset_type(asset.type)
            sensors = {s.metric_key: s for s in self._sensors.list_by_asset(asset.id)}
            behavior = resolve_zone_behavior(self._mode, asset.zone_id)
            intensity = self._generator.zone_intensity(asset.zone_id)
            baselines = self._baselines(asset.type, profile)
            weather_bias = self._weather_bias_by_zone.get(
                asset.zone_id, WeatherBias(source="scenario_only")
            )

            values = self._generator.tick_metrics(
                asset_id=asset.id,
                asset_type=asset.type,
                zone_id=asset.zone_id,
                behavior=behavior,
                intensity=intensity,
                baselines=baselines,
                weather_bias=weather_bias,
            )

            for metric in metric_defs:
                key = metric["key"]
                if key not in values:
                    continue
                sensor = sensors.get(key)
                unit = sensor.unit if sensor is not None else metric["unit"]
                envelope = self._generator.envelope(key, unit=unit, value=values[key])
                profile_key = renewables_metrics.PROFILE_FIELD_BY_METRIC.get(key)
                if profile_key:
                    profile[profile_key] = envelope["value"]

                topic = self._topics.telemetry_topic(
                    corridor_id=asset.corridor_id,
                    utility_kind=asset.utility_kind,
                    asset_id=asset.id,
                    metric_key=key,
                )
                yield topic, envelope, asset.id, asset.utility_kind

            asset.profile = profile
            attributes.flag_modified(asset, "profile")

    def run_once_json(self) -> list[dict[str, Any]]:
        return [{"topic": t, "payload": p} for t, p, _, _ in self.iter_messages()]

    def persist_tick(self) -> int:
        """Generate one full tick and persist each point via TelemetryService.

        Per-metric evaluate_*=False, then one ``evaluate_condition`` per touched
        asset (Buildings peer pattern). MQTT path stays ingestion-driven.
        """
        self.ramp_scenarios()
        self.refresh_weather_bias()
        service = TelemetryService(self._db)
        count = 0
        touched: set[str] = set()
        for _topic, payload, asset_id, utility_kind in self.iter_messages():
            envelope = TelemetryEnvelope.model_validate(payload)
            service.persist_envelope(
                asset_id=asset_id,
                metric_key=payload["metric_key"],
                envelope=envelope,
                utility_kind=utility_kind,
                commit=False,
                evaluate_power=False,
                evaluate_gas=False,
                evaluate_communications=False,
                evaluate_road=False,
                evaluate_buildings=False,
                evaluate_renewables=False,
            )
            touched.add(asset_id)
            count += 1
        # One rule-based condition pass per asset per tick (not per metric).
        # U2.5: evaluate_condition also set-diff syncs Alerts (no auto-WO).
        from app.services.renewables_service import RenewablesService

        renewables = RenewablesService(self._db)
        for asset_id in sorted(touched):
            renewables.evaluate_condition(asset_id)
        self._db.commit()
        return count

    def publish_tick(self, publisher: MqttPublisher) -> int:
        """Generate one full tick and publish to MQTT (ingestion persists)."""
        self.ramp_scenarios()
        self.refresh_weather_bias()
        count = 0
        for topic, payload, _asset_id, _kind in self.iter_messages():
            publisher.publish(topic, payload)
            count += 1
        self._db.commit()
        return count

    @staticmethod
    def _baselines(asset_type: str, profile: dict[str, Any]) -> dict[str, float]:
        defaults = _DEFAULT_BASELINES.get(asset_type, {})
        out: dict[str, float] = {}
        for metric_key in renewables_metrics.ASSET_TYPE_METRICS.get(asset_type, []):
            if metric_key == "inverter_online":
                continue
            nominal_key = _NOMINAL_BY_METRIC.get(metric_key)
            nominal = profile.get(nominal_key) if nominal_key else None
            if isinstance(nominal, (int, float)):
                out[metric_key] = float(nominal)
            elif metric_key in defaults:
                out[metric_key] = float(defaults[metric_key])
            else:
                out[metric_key] = 0.0
        return out


def _bias_from_current(current: Any) -> WeatherBias:
    """Map WeatherService current fields → mild telemetry bias (POC ASSUMPTION)."""
    wind_kmh = float(getattr(current, "wind_speed_kmh", 0.0) or 0.0)
    precip = float(getattr(current, "precipitation_mm", 0.0) or 0.0)
    code = int(getattr(current, "weather_code", 0) or 0)

    wind_ms = wind_kmh / 3.6

    # Mild precip / adverse-code dampening for solar — not satellite irradiance.
    solar_dampen = 1.0
    if precip >= 5.0:
        solar_dampen *= 0.55
    elif precip >= 1.0:
        solar_dampen *= 0.75
    elif precip >= 0.2:
        solar_dampen *= 0.90
    if code in _ADVERSE_WEATHER_CODES:
        solar_dampen *= 0.85
    solar_dampen = max(0.25, min(1.0, solar_dampen))

    # Mild power factor: wind resource up → wind/power bias; solar dampened → down.
    # Applied uniformly; generator still type-filters which metrics exist.
    power_factor = 0.85 + 0.15 * solar_dampen
    if wind_ms > 0:
        # Soft uplift toward higher wind without claiming certified power curve.
        power_factor = min(1.15, power_factor * (1.0 + 0.02 * max(0.0, wind_ms - 5.0)))

    return WeatherBias(
        wind_speed_ms_target=wind_ms,
        solar_dampen=solar_dampen,
        power_factor=power_factor,
        source="open_meteo",
    )


def run_continuous(
    *,
    interval_seconds: float = 5.0,
    max_ticks: int | None = None,
    seed: int | None = 42,
    mode: RenewablesScenarioMode = RenewablesScenarioMode.MIXED,
    settings: Settings | None = None,
) -> None:
    """
    Continuously generate Renewables telemetry.

    Keeps one simulator instance (and generator/FSM state) across ticks so
    degradation trends and sticky inverter faults remain temporal.
    """
    settings = settings or get_settings()
    publisher: MqttPublisher | None = None
    ticks = 0

    if settings.mqtt_enabled:
        publisher = MqttPublisher(settings)
        publisher.start()
        logger.info(
            "Renewables simulator mode=MQTT scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )
    else:
        logger.info(
            "Renewables simulator mode=DIRECT_DB scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )

    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(db, seed=seed, mode=mode)
        while max_ticks is None or ticks < max_ticks:
            try:
                if publisher is not None:
                    count = sim.publish_tick(publisher)
                else:
                    count = sim.persist_tick()
                ticks += 1
                logger.info(
                    "Renewables tick %s wrote/published %s telemetry points",
                    ticks,
                    count,
                )
            except Exception:
                logger.exception("Renewables simulator tick failed")
                db.rollback()
            time.sleep(interval_seconds)
    finally:
        if publisher is not None:
            publisher.stop()
        db.close()


def dump_sample(messages: list[dict[str, Any]], *, limit: int = 5) -> str:
    sample = messages[:limit]
    return json.dumps(sample, indent=2)
