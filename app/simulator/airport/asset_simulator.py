"""Airport asset simulator — continuous telemetry for seeded Airport assets.

Optional Open-Meteo soft-fetch modulates drainage / lighting stress / power / HVAC.
Provider down → scenario-only (structured log; never fabricate “live weather”).
Weather must not write asset.health / condition / status — health is rules-only
from telemetry (AirportService.evaluate_condition).

Honesty:
  Open-Meteo fields used: precipitation_mm, weather_code, wind_speed_kmh.
  No fake RVR / ATC / airside weather products.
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
from app.simulator.airport.scenarios import (
    AirportScenarioMode,
    degradation_increment,
    resolve_zone_behavior,
)
from app.simulator.airport.telemetry_generator import (
    AirportTelemetryGenerator,
    WeatherBias,
)
from app.simulator.publishers.mqtt_publisher import MqttPublisher
from app.utilities.airport import metrics as airport_metrics

logger = get_logger(__name__)

# Nominal profile keys seeded in U3.2 — do not invent a second baseline set.
_NOMINAL_BY_METRIC: dict[str, str] = {
    "power_draw_kw": "nominal_power_draw_kw",
    "fuel_level_pct": "nominal_fuel_level_pct",
    "space_temp_c": "nominal_space_temp_c",
    "hvac_load_pct": "nominal_hvac_load_pct",
    "drainage_level_pct": "nominal_drainage_level_pct",
}

# Fallback only if profile nominals are missing (should not happen after U3.2 seed).
_DEFAULT_BASELINES: dict[str, dict[str, float]] = {
    "airfield_lighting": {"power_draw_kw": 25.0},
    "fuel_farm": {"power_draw_kw": 20.0, "fuel_level_pct": 70.0},
    "terminal_hvac": {
        "power_draw_kw": 120.0,
        "space_temp_c": 24.0,
        "hvac_load_pct": 55.0,
    },
    "apron_drainage": {"power_draw_kw": 8.0, "drainage_level_pct": 35.0},
}

# WMO codes commonly treated as overcast / precip / storm for mild stress.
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


class AirportAssetSimulator:
    """
    Iterates Airport assets/sensors and yields MQTT topic + JSON payload pairs.

    ``run_continuous`` persists every reading (direct DB) or publishes to MQTT
    when ``MQTT_ENABLED=true``. DIRECT_DB path batch-evaluates condition once per
    asset per tick (U3.4). MQTT path stays ingestion-driven.
    """

    def __init__(
        self,
        db: Session,
        *,
        seed: int | None = 42,
        mode: AirportScenarioMode = AirportScenarioMode.MIXED,
        weather_enabled: bool = True,
    ) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._sensors = SensorRepository(db)
        self._generator = AirportTelemetryGenerator(seed=seed)
        self._mode = mode
        self._topics = topic_config_from_settings(get_settings())
        self._weather_enabled = weather_enabled
        self._weather_bias_by_zone: dict[str, WeatherBias] = {}

    @property
    def mode(self) -> AirportScenarioMode:
        return self._mode

    @property
    def generator(self) -> AirportTelemetryGenerator:
        return self._generator

    def ramp_scenarios(self) -> None:
        """Advance degrading-zone intensity once per tick (temporal progression)."""
        seen: set[str] = set()
        for asset in self._assets.list(utility_kind="airport"):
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

        zones = {a.zone_id for a in self._assets.list(utility_kind="airport")}
        weather = WeatherService(self._db)
        for zone_id in sorted(zones):
            try:
                current = weather.get_current(zone_id=zone_id)
                bias = _bias_from_current(current)
                self._weather_bias_by_zone[zone_id] = bias
                logger.info(
                    "Airport weather bias zone=%s source=open_meteo "
                    "wind_kmh=%.1f precip_mm=%.2f weather_code=%s "
                    "drainage_boost=%.2f lighting_stress=%.3f power_factor=%.3f",
                    zone_id,
                    float(current.wind_speed_kmh),
                    float(current.precipitation_mm),
                    int(current.weather_code),
                    bias.drainage_boost,
                    bias.lighting_stress,
                    bias.power_factor,
                )
            except (WeatherUnavailableError, Exception) as exc:
                # Honest fallback — scenario-only; do not fabricate live weather.
                self._weather_bias_by_zone[zone_id] = WeatherBias(source="scenario_only")
                logger.warning(
                    "Airport weather provider unavailable zone=%s — "
                    "scenario-only telemetry (no live-weather claim): %s",
                    zone_id,
                    exc,
                )

    def iter_messages(self) -> Iterator[tuple[str, dict[str, Any], str, str]]:
        """Yield ``(topic, payload, asset_id, utility_kind)``."""
        assets = self._assets.list(utility_kind="airport")
        for asset in assets:
            profile = dict(asset.profile or {})
            metric_defs = airport_metrics.metrics_for_asset_type(asset.type)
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
                profile_key = airport_metrics.PROFILE_FIELD_BY_METRIC.get(key)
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
        asset (Renewables/Buildings peer pattern). MQTT path stays ingestion-driven.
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
                evaluate_airport=False,
            )
            touched.add(asset_id)
            count += 1
        # One rule-based condition pass per asset per tick (not per metric).
        # U3.5: evaluate_condition also set-diff syncs Alerts (no auto-WO).
        from app.services.airport_service import AirportService

        airport = AirportService(self._db)
        for asset_id in sorted(touched):
            airport.evaluate_condition(asset_id)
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
        for metric_key in airport_metrics.ASSET_TYPE_METRICS.get(asset_type, []):
            if metric_key in {"lighting_ok", "fuel_system_ok", "pump_online"}:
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

    drainage_boost = 0.0
    if precip >= 5.0:
        drainage_boost = 12.0
    elif precip >= 1.0:
        drainage_boost = 6.0
    elif precip >= 0.2:
        drainage_boost = 2.0

    lighting_stress = 0.0
    if precip >= 5.0:
        lighting_stress += 0.12
    elif precip >= 1.0:
        lighting_stress += 0.06
    if code in _ADVERSE_WEATHER_CODES:
        lighting_stress += 0.08
    if wind_kmh >= 50.0:
        lighting_stress += 0.05
    lighting_stress = min(0.35, lighting_stress)

    power_factor = 1.0
    hvac_load_boost = 0.0
    if code in _ADVERSE_WEATHER_CODES:
        power_factor = 1.04
        hvac_load_boost = 3.0
    if precip >= 1.0:
        power_factor = min(1.08, power_factor * 1.02)
        hvac_load_boost += 2.0

    return WeatherBias(
        drainage_boost=drainage_boost,
        lighting_stress=lighting_stress,
        power_factor=power_factor,
        hvac_load_boost=hvac_load_boost,
        source="open_meteo",
    )


def run_continuous(
    *,
    interval_seconds: float = 5.0,
    max_ticks: int | None = None,
    seed: int | None = 42,
    mode: AirportScenarioMode = AirportScenarioMode.MIXED,
    settings: Settings | None = None,
) -> None:
    """
    Continuously generate Airport telemetry.

    Keeps one simulator instance (and generator/FSM state) across ticks so
    degradation trends and sticky discrete faults remain temporal.
    """
    settings = settings or get_settings()
    publisher: MqttPublisher | None = None
    ticks = 0

    if settings.mqtt_enabled:
        publisher = MqttPublisher(settings)
        publisher.start()
        logger.info(
            "Airport simulator mode=MQTT scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )
    else:
        logger.info(
            "Airport simulator mode=DIRECT_DB scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )

    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(db, seed=seed, mode=mode)
        while max_ticks is None or ticks < max_ticks:
            try:
                if publisher is not None:
                    count = sim.publish_tick(publisher)
                else:
                    count = sim.persist_tick()
                ticks += 1
                logger.info(
                    "Airport tick %s wrote/published %s telemetry points",
                    ticks,
                    count,
                )
            except Exception:
                logger.exception("Airport simulator tick failed")
                db.rollback()
            time.sleep(interval_seconds)
    finally:
        if publisher is not None:
            publisher.stop()
        db.close()


def dump_sample(messages: list[dict[str, Any]], *, limit: int = 5) -> str:
    sample = messages[:limit]
    return json.dumps(sample, indent=2)
