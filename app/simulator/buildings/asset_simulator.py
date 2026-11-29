"""Buildings asset simulator — continuous telemetry for seeded Buildings assets."""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

from sqlalchemy.orm import Session, attributes

from app.api.schemas.telemetry import TelemetryEnvelope
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.session import SessionLocal
from app.domain.repositories import AssetRepository, SensorRepository
from app.ingestion.mqtt.topics import topic_config_from_settings
from app.services.telemetry_service import TelemetryService
from app.simulator.buildings.scenarios import (
    BuildingsScenarioMode,
    degradation_increment,
    resolve_zone_behavior,
)
from app.simulator.buildings.telemetry_generator import BuildingsTelemetryGenerator
from app.simulator.publishers.mqtt_publisher import MqttPublisher
from app.utilities.buildings import metrics as buildings_metrics

logger = get_logger(__name__)

# Nominal profile keys seeded in U1.2 — do not invent a second baseline set.
_NOMINAL_BY_METRIC: dict[str, str] = {
    "space_temp_c": "nominal_space_temp_c",
    "hvac_load_pct": "nominal_hvac_load_pct",
    "power_draw_kw": "nominal_power_draw_kw",
}

# Fallback only if profile nominals are missing (should not happen after U1.2 seed).
_DEFAULT_BASELINES: dict[str, dict[str, float]] = {
    "admin_block": {"space_temp_c": 24.0, "power_draw_kw": 45.0},
    "hvac_plant": {
        "space_temp_c": 22.0,
        "hvac_load_pct": 55.0,
        "power_draw_kw": 120.0,
    },
    "fire_system": {"power_draw_kw": 2.5},
    "utility_block": {"power_draw_kw": 35.0},
}


class BuildingsAssetSimulator:
    """
    Iterates Buildings assets/sensors and yields MQTT topic + JSON payload pairs.

    ``run_continuous`` persists every reading (direct DB) or publishes to MQTT
    when ``MQTT_ENABLED=true``. Does not invoke health evaluation (U1.4).
    """

    def __init__(
        self,
        db: Session,
        *,
        seed: int | None = 42,
        mode: BuildingsScenarioMode = BuildingsScenarioMode.MIXED,
    ) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._sensors = SensorRepository(db)
        self._generator = BuildingsTelemetryGenerator(seed=seed)
        self._mode = mode
        self._topics = topic_config_from_settings(get_settings())

    @property
    def mode(self) -> BuildingsScenarioMode:
        return self._mode

    @property
    def generator(self) -> BuildingsTelemetryGenerator:
        return self._generator

    def ramp_scenarios(self) -> None:
        """Advance degrading-zone intensity once per tick (temporal progression)."""
        seen: set[str] = set()
        for asset in self._assets.list(utility_kind="buildings"):
            zone_id = asset.zone_id
            if zone_id in seen:
                continue
            seen.add(zone_id)
            behavior = resolve_zone_behavior(self._mode, zone_id)
            self._generator.ramp_zone_intensity(zone_id, degradation_increment(behavior))

    def iter_messages(self) -> Iterator[tuple[str, dict[str, Any], str, str]]:
        """Yield ``(topic, payload, asset_id, utility_kind)``."""
        assets = self._assets.list(utility_kind="buildings")
        for asset in assets:
            profile = dict(asset.profile or {})
            metric_defs = buildings_metrics.metrics_for_asset_type(asset.type)
            sensors = {s.metric_key: s for s in self._sensors.list_by_asset(asset.id)}
            behavior = resolve_zone_behavior(self._mode, asset.zone_id)
            intensity = self._generator.zone_intensity(asset.zone_id)
            baselines = self._baselines(asset.type, profile)

            values = self._generator.tick_metrics(
                asset_id=asset.id,
                asset_type=asset.type,
                zone_id=asset.zone_id,
                behavior=behavior,
                intensity=intensity,
                baselines=baselines,
            )

            for metric in metric_defs:
                key = metric["key"]
                if key not in values:
                    continue
                sensor = sensors.get(key)
                unit = sensor.unit if sensor is not None else metric["unit"]
                envelope = self._generator.envelope(key, unit=unit, value=values[key])
                profile_key = buildings_metrics.PROFILE_FIELD_BY_METRIC.get(key)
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
        """Generate one full tick and persist each point via TelemetryService."""
        self.ramp_scenarios()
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
            )
            touched.add(asset_id)
            count += 1
        # One rule-based condition pass per asset per tick (not per metric).
        # U1.5: evaluate_condition also set-diff syncs Alerts (no auto-WO).
        from app.services.buildings_service import BuildingsService

        buildings = BuildingsService(self._db)
        for asset_id in sorted(touched):
            buildings.evaluate_condition(asset_id)
        self._db.commit()
        return count

    def publish_tick(self, publisher: MqttPublisher) -> int:
        """Generate one full tick and publish to MQTT (ingestion persists)."""
        self.ramp_scenarios()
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
        for metric_key in buildings_metrics.ASSET_TYPE_METRICS.get(asset_type, []):
            if metric_key not in {"space_temp_c", "hvac_load_pct", "power_draw_kw"}:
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


def run_continuous(
    *,
    interval_seconds: float = 5.0,
    max_ticks: int | None = None,
    seed: int | None = 42,
    mode: BuildingsScenarioMode = BuildingsScenarioMode.MIXED,
    settings: Settings | None = None,
) -> None:
    """
    Continuously generate Buildings telemetry.

    Keeps one simulator instance (and generator/FSM state) across ticks so
    degradation trends and sticky faults remain temporal.
    """
    settings = settings or get_settings()
    publisher: MqttPublisher | None = None
    ticks = 0

    if settings.mqtt_enabled:
        publisher = MqttPublisher(settings)
        publisher.start()
        logger.info(
            "Buildings simulator mode=MQTT scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )
    else:
        logger.info(
            "Buildings simulator mode=DIRECT_DB scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )

    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=seed, mode=mode)
        while max_ticks is None or ticks < max_ticks:
            try:
                if publisher is not None:
                    count = sim.publish_tick(publisher)
                else:
                    count = sim.persist_tick()
                ticks += 1
                logger.info(
                    "Buildings tick %s wrote/published %s telemetry points",
                    ticks,
                    count,
                )
            except Exception:
                logger.exception("Buildings simulator tick failed")
                db.rollback()
            time.sleep(interval_seconds)
    finally:
        if publisher is not None:
            publisher.stop()
        db.close()


def dump_sample(messages: list[dict[str, Any]], *, limit: int = 5) -> str:
    sample = messages[:limit]
    return json.dumps(sample, indent=2)
