"""CLI: continuous Rail telemetry simulator.

Usage:
  python -m app.simulator.rail
  python -m app.simulator.rail --once
  python -m app.simulator.rail --mode mixed --ticks 10
  python -m app.simulator.rail --mode normal --interval 5
  python -m app.simulator.rail --no-weather
"""

from __future__ import annotations

import argparse

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import SessionLocal
from app.simulator.publishers.mqtt_publisher import MqttPublisher
from app.simulator.rail.asset_simulator import (
    RailAssetSimulator,
    dump_sample,
    run_continuous,
)
from app.simulator.rail.scenarios import RailScenarioMode

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rail utility telemetry simulator")
    parser.add_argument("--once", action="store_true", help="Run a single tick then exit")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between ticks")
    parser.add_argument("--ticks", type=int, default=None, help="Stop after N ticks")
    parser.add_argument("--limit", type=int, default=5, help="Sample rows to print with --once")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible walks")
    parser.add_argument(
        "--mode",
        type=str,
        default=RailScenarioMode.MIXED.value,
        choices=[m.value for m in RailScenarioMode],
        help="Scenario mode: normal | degrading | mixed (A/B normal, C/D degrading)",
    )
    parser.add_argument(
        "--no-weather",
        action="store_true",
        help="Disable Open-Meteo soft-fetch (scenario-only)",
    )
    args = parser.parse_args()

    configure_logging("INFO")
    settings = get_settings()
    mode = RailScenarioMode(args.mode)
    weather_enabled = not args.no_weather

    if args.once:
        db = SessionLocal()
        publisher: MqttPublisher | None = None
        try:
            sim = RailAssetSimulator(
                db, seed=args.seed, mode=mode, weather_enabled=weather_enabled
            )
            sample = dump_sample(sim.run_once_json(), limit=args.limit)
            sim = RailAssetSimulator(
                db, seed=args.seed, mode=mode, weather_enabled=weather_enabled
            )
            if settings.mqtt_enabled:
                publisher = MqttPublisher(settings)
                publisher.start()
                count = sim.publish_tick(publisher)
                mode_label = "MQTT"
            else:
                count = sim.persist_tick()
                mode_label = "DIRECT_DB"
            print(sample)
            print(f"{mode_label}: {count} telemetry points (scenario={mode.value})")
            logger.info("%s Rail tick complete (%s points)", mode_label, count)
        finally:
            if publisher is not None:
                publisher.stop()
            db.close()
        return

    run_continuous(
        interval_seconds=args.interval,
        max_ticks=args.ticks,
        seed=args.seed,
        mode=mode,
        settings=settings,
    )


if __name__ == "__main__":
    main()
