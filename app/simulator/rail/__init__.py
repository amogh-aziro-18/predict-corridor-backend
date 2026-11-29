"""Rail telemetry simulator — U4.3.

Scenario modes + continuous walks + sticky discrete FSMs.
Optional Open-Meteo soft-fetch with scenario-only fallback.
Health / alerts / FE / ML belong to later U4 slices.
"""

from app.simulator.rail.asset_simulator import RailAssetSimulator
from app.simulator.rail.scenarios import RailScenarioMode

__all__ = ["RailAssetSimulator", "RailScenarioMode"]
