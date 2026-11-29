"""Road asset simulator — continuous telemetry for seeded Road assets."""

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
from app.simulator.publishers.mqtt_publisher import MqttPublisher
from app.simulator.road.scenarios import (
    RoadScenarioMode,
    degradation_increment,
    resolve_zone_behavior,
)
from app.simulator.road.telemetry_generator import RoadTelemetryGenerator
from app.utilities.road import metrics as road_metrics

logger = get_logger(__name__)

# Nominal profile keys seeded in Phase R2 — do not invent a second baseline set.
_NOMINAL_BY_METRIC: dict[str, str] = {
    "avg_speed_kmh": "nominal_avg_speed_kmh",
    "traffic_volume_vph": "nominal_traffic_volume_vph",
    "congestion_index": "nominal_congestion_index",
    "surface_condition_index": "nominal_surface_condition_index",
    "lane_availability": "nominal_lane_availability",
}

# Fallback only if profile nominals are missing (should not happen after R2 seed).
_DEFAULT_BASELINES: dict[str, dict[str, float]] = {
    "road_segment": {
        "avg_speed_kmh": 45.0,
        "traffic_volume_vph": 1000.0,
        "congestion_index": 0.30,
        "surface_condition_index": 85.0,
        "lane_availability": 1.0,
    },
    "junction": {
        "lane_availability": 1.0,
    },
}


class RoadAssetSimulator:
    """
    Iterates Road assets/sensors and yields MQTT topic + JSON payload pairs.

    ``run_continuous`` persists every reading (direct DB) or publishes to MQTT
    when ``MQTT_ENABLED=true``. Condition assessment runs once per Road asset
    per tick (Phase R3).
    """

    def __init__(
        self,
        db: Session,
        *,
        seed: int | None = 42,
        mode: RoadScenarioMode = RoadScenarioMode.MIXED,
    ) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._sensors = SensorRepository(db)
        self._generator = RoadTelemetryGenerator(seed=seed)
        self._mode = mode
        self._topics = topic_config_from_settings(get_settings())

    @property
    def mode(self) -> RoadScenarioMode:
        return self._mode

    @property
    def generator(self) -> RoadTelemetryGenerator:
        return self._generator

    def ramp_scenarios(self) -> None:
        """Advance degrading-zone intensity once per tick (temporal progression)."""
        seen: set[str] = set()
        for asset in self._assets.list(utility_kind="road"):
            zone_id = asset.zone_id
            if zone_id in seen:
                continue
            seen.add(zone_id)
            behavior = resolve_zone_behavior(self._mode, zone_id)
            self._generator.ramp_zone_intensity(zone_id, degradation_increment(behavior))

    def iter_messages(self) -> Iterator[tuple[str, dict[str, Any], str, str]]:
        """Yield ``(topic, payload, asset_id, utility_kind)``."""
        assets = self._assets.list(utility_kind="road")
        for asset in assets:
            profile = dict(asset.profile or {})
            metric_defs = road_metrics.metrics_for_asset_type(asset.type)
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
                profile_key = road_metrics.PROFILE_FIELD_BY_METRIC.get(key)
                if profile_key:
                    profile[profile_key] = envelope["value"]

                topic = self._topics.telemetry_topic(
                    corridor_id=asset.corridor_id,
                    utility_kind=asset.utility_kind,
                    asset_id=asset.id,
                    metric_key=key,
                )
                yield topic, envelope, asset.id, asset.utility_kind

            # Persist profile snapshot; preserve RoadService condition metadata.
            current = dict(asset.profile or {})
            for key in (
                "condition",
                "condition_drivers",
                "condition_alert_codes",
                "assessment_kind",
            ):
                if key in current:
                    profile[key] = current[key]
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
            )
            touched.add(asset_id)
            count += 1
        # One rule-based condition pass per asset per tick (not per metric).
        from app.services.road_service import RoadService

        road = RoadService(self._db)
        for asset_id in sorted(touched):
            road.evaluate_condition(asset_id)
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
        defaults = _DEFAULT_BASELINES.get(asset_type, _DEFAULT_BASELINES["road_segment"])
        out: dict[str, float] = {}
        metric_keys = (
            list(defaults.keys())
            if asset_type == "junction"
            else list(_NOMINAL_BY_METRIC.keys())
        )
        for metric_key in metric_keys:
            nominal_key = _NOMINAL_BY_METRIC.get(metric_key)
            nominal = profile.get(nominal_key) if nominal_key else None
            if isinstance(nominal, (int, float)):
                out[metric_key] = float(nominal)
            else:
                out[metric_key] = float(defaults.get(metric_key, 1.0))
        return out


def run_continuous(
    *,
    interval_seconds: float = 5.0,
    max_ticks: int | None = None,
    seed: int | None = 42,
    mode: RoadScenarioMode = RoadScenarioMode.MIXED,
    settings: Settings | None = None,
) -> None:
    """
    Continuously generate Road telemetry.

    Keeps one simulator instance (and generator/FSM state) across ticks so
    traffic pressure trends and sticky incidents remain temporal.
    """
    settings = settings or get_settings()
    publisher: MqttPublisher | None = None
    ticks = 0

    if settings.mqtt_enabled:
        publisher = MqttPublisher(settings)
        publisher.start()
        logger.info(
            "Road simulator mode=MQTT scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )
    else:
        logger.info(
            "Road simulator mode=DIRECT_DB scenario=%s interval=%ss",
            mode.value,
            interval_seconds,
        )

    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=seed, mode=mode)
        while max_ticks is None or ticks < max_ticks:
            try:
                if publisher is not None:
                    count = sim.publish_tick(publisher)
                else:
                    count = sim.persist_tick()
                ticks += 1
                logger.info(
                    "Road tick %s wrote/published %s telemetry points",
                    ticks,
                    count,
                )
            except Exception:
                logger.exception("Road simulator tick failed")
                db.rollback()
            time.sleep(interval_seconds)
    finally:
        if publisher is not None:
            publisher.stop()
        db.close()


def dump_sample(messages: list[dict[str, Any]], *, limit: int = 5) -> str:
    sample = messages[:limit]
    return json.dumps(sample, indent=2)
