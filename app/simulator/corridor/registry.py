"""Registry of live utility simulators for the corridor master orchestrator.

Port is intentionally absent. Flag support mirrors each utility's existing
``python -m app.simulator.<utility>`` CLI — do not invent flags children reject.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class UtilitySimSpec:
    """One live utility simulator module and the CLI flags it understands."""

    name: str
    module: str
    supports_mode: bool
    supports_no_weather: bool


# Order matches corridor live kinds (Water → Rail). Port is not simulated.
CORRIDOR_UTILITY_SIMS: tuple[UtilitySimSpec, ...] = (
    UtilitySimSpec(
        name="water",
        module="app.simulator.water",
        supports_mode=False,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="power",
        module="app.simulator.power",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="gas",
        module="app.simulator.gas",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="communications",
        module="app.simulator.communications",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="road",
        module="app.simulator.road",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="buildings",
        module="app.simulator.buildings",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="renewables",
        module="app.simulator.renewables",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="airport",
        module="app.simulator.airport",
        supports_mode=True,
        supports_no_weather=False,
    ),
    UtilitySimSpec(
        name="rail",
        module="app.simulator.rail",
        supports_mode=True,
        supports_no_weather=True,
    ),
)

CORRIDOR_UTILITY_NAMES: tuple[str, ...] = tuple(s.name for s in CORRIDOR_UTILITY_SIMS)

_SPEC_BY_NAME: dict[str, UtilitySimSpec] = {s.name: s for s in CORRIDOR_UTILITY_SIMS}


@dataclass(frozen=True)
class ChildRunOptions:
    """Shared CLI options forwarded to child simulator processes."""

    once: bool = False
    interval: float = 5.0
    ticks: int | None = None
    seed: int = 42
    mode: str = "mixed"
    no_weather: bool = False
    limit: int = 5


def get_spec(name: str) -> UtilitySimSpec:
    key = str(name or "").strip().lower()
    try:
        return _SPEC_BY_NAME[key]
    except KeyError as exc:
        known = ", ".join(CORRIDOR_UTILITY_NAMES)
        raise ValueError(f"Unknown utility simulator {name!r}. Known: {known}") from exc


def resolve_specs(utilities: Sequence[str] | None = None) -> tuple[UtilitySimSpec, ...]:
    """Resolve ordered specs for all live kinds or a selected subset."""
    if not utilities:
        return CORRIDOR_UTILITY_SIMS
    resolved: list[UtilitySimSpec] = []
    seen: set[str] = set()
    for raw in utilities:
        spec = get_spec(raw)
        if spec.name in seen:
            continue
        seen.add(spec.name)
        resolved.append(spec)
    if not resolved:
        raise ValueError("No utilities selected")
    return tuple(resolved)


def parse_utilities_csv(raw: str | None) -> tuple[str, ...] | None:
    """Parse ``water,power,rail`` → names. Empty / None → all live utilities."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return tuple(parts) if parts else None


def build_child_argv(
    spec: UtilitySimSpec,
    options: ChildRunOptions,
    *,
    python_executable: str,
) -> list[str]:
    """
    Build argv for one child: ``python -m app.simulator.<util> …``.

    Omits ``--mode`` / ``--no-weather`` when the child CLI does not support them
    (e.g. water has no ``--mode``).
    """
    argv: list[str] = [python_executable, "-m", spec.module]
    if options.once:
        argv.append("--once")
        argv.extend(["--limit", str(int(options.limit))])
    else:
        argv.extend(["--interval", str(float(options.interval))])
        if options.ticks is not None:
            argv.extend(["--ticks", str(int(options.ticks))])
    argv.extend(["--seed", str(int(options.seed))])
    if spec.supports_mode:
        argv.extend(["--mode", str(options.mode)])
    if options.no_weather and spec.supports_no_weather:
        argv.append("--no-weather")
    return argv


def build_all_child_argv(
    options: ChildRunOptions,
    *,
    python_executable: str,
    utilities: Iterable[str] | None = None,
) -> list[tuple[UtilitySimSpec, list[str]]]:
    specs = resolve_specs(list(utilities) if utilities is not None else None)
    return [
        (spec, build_child_argv(spec, options, python_executable=python_executable))
        for spec in specs
    ]


__all__ = [
    "CORRIDOR_UTILITY_NAMES",
    "CORRIDOR_UTILITY_SIMS",
    "ChildRunOptions",
    "UtilitySimSpec",
    "build_all_child_argv",
    "build_child_argv",
    "get_spec",
    "parse_utilities_csv",
    "resolve_specs",
]
