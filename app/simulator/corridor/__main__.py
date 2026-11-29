"""CLI: master corridor telemetry simulator (orchestrate · don’t rewrite).

Spawns the nine live utility simulator modules as subprocesses. Default story
is MIXED (A/B normal · C degrading · D strong) for utilities that support
``--mode``. Water has no ``--mode`` — that child omits it.

Usage:
  python -m app.simulator.corridor --mode mixed --interval 5
  python -m app.simulator.corridor --once
  python -m app.simulator.corridor --ticks 10 --utilities water,power,rail
  python -m app.simulator.corridor --no-weather

Single-utility (unchanged):
  python -m app.simulator.rail --once
  python -m app.simulator.water --interval 5
"""

from __future__ import annotations

import argparse
import sys

from app.core.logging import configure_logging, get_logger
from app.simulator.corridor.orchestrator import run_corridor
from app.simulator.corridor.registry import (
    CORRIDOR_UTILITY_NAMES,
    ChildRunOptions,
    parse_utilities_csv,
)

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Master corridor simulator — spawn all 9 live utility tick CLIs "
            "(water…rail). Port is not simulated. Does not change health/alerts/ML."
        ),
        epilog=(
            "Examples:\n"
            "  python -m app.simulator.corridor --once\n"
            "  python -m app.simulator.corridor --mode mixed --interval 5\n"
            "  python -m app.simulator.corridor --ticks 10 --utilities water,rail\n"
            "  python -m app.simulator.rail --once   # single utility still works\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single tick in each child then exit",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Seconds between ticks (continuous children; ignored with --once)",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Stop each continuous child after N ticks",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed forwarded to each child",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="mixed",
        choices=("normal", "degrading", "mixed"),
        help="Scenario mode for children that support --mode (default: mixed)",
    )
    parser.add_argument(
        "--utilities",
        type=str,
        default=None,
        help=(
            "Comma-separated subset of live utilities "
            f"(default: all of {','.join(CORRIDOR_UTILITY_NAMES)})"
        ),
    )
    parser.add_argument(
        "--no-weather",
        action="store_true",
        help="Forward --no-weather to children that support it (currently rail)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Sample rows to print with --once (forwarded to children)",
    )
    args = parser.parse_args(argv)

    configure_logging("INFO")

    try:
        selected = parse_utilities_csv(args.utilities)
        if selected is not None:
            # Validate early for a clear CLI error.
            from app.simulator.corridor.registry import resolve_specs

            resolve_specs(selected)
    except ValueError as exc:
        parser.error(str(exc))

    options = ChildRunOptions(
        once=bool(args.once),
        interval=float(args.interval),
        ticks=args.ticks,
        seed=int(args.seed),
        mode=str(args.mode),
        no_weather=bool(args.no_weather),
        limit=int(args.limit),
    )

    logger.info(
        "Corridor master starting once=%s mode=%s utilities=%s no_weather=%s",
        options.once,
        options.mode,
        ",".join(selected) if selected else "all",
        options.no_weather,
    )

    result = run_corridor(
        options,
        utilities=list(selected) if selected else None,
    )
    failed = [c for c in result.children if c.exit_code != 0]
    if failed:
        for child in failed:
            logger.error(
                "Child %s failed exit=%s argv=%s",
                child.spec.name,
                child.exit_code,
                " ".join(child.argv),
            )
        return 1
    logger.info("Corridor master finished — %s utilities ok", len(result.children))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
