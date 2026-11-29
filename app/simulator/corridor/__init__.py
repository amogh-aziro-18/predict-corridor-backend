"""Master corridor simulator — orchestrate all 9 live utility tick CLIs.

Does not rewrite generators. Spawns existing ``python -m app.simulator.<utility>``
children (subprocess per utility). Port is not simulated.

Usage::

    python -m app.simulator.corridor --mode mixed --interval 5
    python -m app.simulator.corridor --once
    python -m app.simulator.corridor --ticks 10 --utilities water,power,rail
    python -m app.simulator.corridor --no-weather

Single-utility CLIs remain unchanged::

    python -m app.simulator.rail --once
    python -m app.simulator.water --interval 5
"""

from app.simulator.corridor.registry import (
    CORRIDOR_UTILITY_NAMES,
    CORRIDOR_UTILITY_SIMS,
    ChildRunOptions,
    UtilitySimSpec,
    build_child_argv,
    resolve_specs,
)
from app.simulator.corridor.orchestrator import OrchestratorResult, run_corridor

__all__ = [
    "CORRIDOR_UTILITY_NAMES",
    "CORRIDOR_UTILITY_SIMS",
    "ChildRunOptions",
    "OrchestratorResult",
    "UtilitySimSpec",
    "build_child_argv",
    "resolve_specs",
    "run_corridor",
]
