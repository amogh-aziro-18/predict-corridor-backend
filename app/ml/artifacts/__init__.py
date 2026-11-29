"""
Model artifact locations.

    artifacts/prophet_water.pkl          — corridor Prophet demand (Sprint 6B)
    artifacts/prophet_water_{zone}.pkl   — optional zone-scoped Prophet
    artifacts/pump_xgboost.pkl           — pump PdM (Sprint 6C)
    artifacts/transformer_xgboost.pkl    — Power transformer PdM (Phase 14.3C1)
    artifacts/prophet_power_load.pkl     — Power load forecast (Phase 14.3C2)
    artifacts/gas_xgboost.pkl            — Gas PdM (Phase 15.3)
    artifacts/prophet_gas_demand.pkl     — Gas demand forecast (Phase 15.4)
    artifacts/prophet_road_congestion_{asset_id}.pkl — Road per-segment Prophet (R5.3)
    artifacts/prophet_buildings_hvac_load_{asset_id}.pkl — Buildings per-HVAC Prophet (U1.13.2)
    artifacts/xgboost_buildings_hvac_pdm.pkl — Buildings HVAC PdM (U1.13.3, single shared)
    artifacts/prophet_renewables_active_power_{asset_id}.pkl — Renewables per SOL/WT Prophet (U2.13.2)
    artifacts/xgboost_renewables_inverter_pdm.pkl — Renewables inverter PdM (U2.13.3, single shared)
    artifacts/prophet_airport_hvac_load_{asset_id}.pkl — Airport per-TRM HVAC Prophet (U3.13.2)
    artifacts/xgboost_airport_fuel_farm_pdm.pkl — Airport fuel-farm PdM (U3.13.3, single shared)
    artifacts/prophet_rail_traction_load_{asset_id}.pkl — Rail per-TRAC traction Prophet (U4.13.2)
    artifacts/xgboost_rail_signalling_pdm.pkl — Rail signalling PdM (U4.13.3, single shared)
"""

from __future__ import annotations

from pathlib import Path

ARTIFACT_DIR: Path = Path(__file__).resolve().parent

PROPHET_WATER_PATH: Path = ARTIFACT_DIR / "prophet_water.pkl"
PUMP_XGBOOST_PATH: Path = ARTIFACT_DIR / "pump_xgboost.pkl"
TRANSFORMER_XGBOOST_PATH: Path = ARTIFACT_DIR / "transformer_xgboost.pkl"
PROPHET_POWER_LOAD_PATH: Path = ARTIFACT_DIR / "prophet_power_load.pkl"
GAS_XGBOOST_PATH: Path = ARTIFACT_DIR / "gas_xgboost.pkl"
PROPHET_GAS_DEMAND_PATH: Path = ARTIFACT_DIR / "prophet_gas_demand.pkl"

# Road congestion Prophet — one file per road_segment asset_id.
PROPHET_ROAD_CONGESTION_ARTIFACT_TEMPLATE = "prophet_road_congestion_{asset_id}.pkl"

# Buildings HVAC load Prophet — one file per hvac_plant asset_id.
PROPHET_BUILDINGS_HVAC_LOAD_ARTIFACT_TEMPLATE = (
    "prophet_buildings_hvac_load_{asset_id}.pkl"
)

# Buildings HVAC PdM — one shared corridor artifact (Gas/Power parity).
XGBOOST_BUILDINGS_HVAC_PDM_PATH: Path = ARTIFACT_DIR / "xgboost_buildings_hvac_pdm.pkl"

# Renewables generation Prophet — one file per solar_array / wind_turbine asset_id.
PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE = (
    "prophet_renewables_active_power_{asset_id}.pkl"
)

# Renewables inverter PdM — one shared corridor artifact (U2.13.3).
XGBOOST_RENEWABLES_INVERTER_PDM_PATH: Path = (
    ARTIFACT_DIR / "xgboost_renewables_inverter_pdm.pkl"
)

# Airport terminal HVAC Prophet — one file per terminal_hvac asset_id (U3.13.2).
PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE = (
    "prophet_airport_hvac_load_{asset_id}.pkl"
)

# Airport fuel-farm PdM — one shared corridor artifact (U3.13.3).
XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH: Path = (
    ARTIFACT_DIR / "xgboost_airport_fuel_farm_pdm.pkl"
)

# Rail traction Prophet — one file per traction_substation (TRAC-*) asset_id (U4.13.2).
PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE = (
    "prophet_rail_traction_load_{asset_id}.pkl"
)

# Rail signalling PdM — one shared corridor artifact for SIG-* cabins (U4.13.3).
XGBOOST_RAIL_SIGNALLING_PDM_PATH: Path = (
    ARTIFACT_DIR / "xgboost_rail_signalling_pdm.pkl"
)


def xgboost_buildings_hvac_pdm_path(*, directory: Path | None = None) -> Path:
    """Resolve the single shared Buildings HVAC PdM artifact path."""
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / XGBOOST_BUILDINGS_HVAC_PDM_PATH.name


def prophet_road_congestion_path(
    asset_id: str,
    *,
    directory: Path | None = None,
) -> Path:
    """Resolve per-segment Road Prophet artifact path (safe filename)."""
    safe = str(asset_id).replace("/", "_").replace("\\", "_").strip()
    if not safe:
        raise ValueError("asset_id is required for Road Prophet artifact path")
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / PROPHET_ROAD_CONGESTION_ARTIFACT_TEMPLATE.format(asset_id=safe)


def prophet_buildings_hvac_load_path(
    asset_id: str,
    *,
    directory: Path | None = None,
) -> Path:
    """Resolve per-HVAC Buildings Prophet artifact path (safe filename)."""
    safe = str(asset_id).replace("/", "_").replace("\\", "_").strip()
    if not safe:
        raise ValueError("asset_id is required for Buildings Prophet artifact path")
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / PROPHET_BUILDINGS_HVAC_LOAD_ARTIFACT_TEMPLATE.format(
        asset_id=safe
    )


def prophet_renewables_active_power_path(
    asset_id: str,
    *,
    directory: Path | None = None,
) -> Path:
    """Resolve per-generation Renewables Prophet artifact path (safe filename)."""
    safe = str(asset_id).replace("/", "_").replace("\\", "_").strip()
    if not safe:
        raise ValueError(
            "asset_id is required for Renewables Prophet artifact path"
        )
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE.format(
        asset_id=safe
    )


def xgboost_renewables_inverter_pdm_path(*, directory: Path | None = None) -> Path:
    """Resolve the single shared Renewables inverter PdM artifact path (U2.13.3)."""
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name


def prophet_airport_hvac_load_path(
    asset_id: str,
    *,
    directory: Path | None = None,
) -> Path:
    """Resolve per-TRM Airport Prophet artifact path (safe filename)."""
    safe = str(asset_id).replace("/", "_").replace("\\", "_").strip()
    if not safe:
        raise ValueError("asset_id is required for Airport Prophet artifact path")
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE.format(
        asset_id=safe
    )


def xgboost_airport_fuel_farm_pdm_path(*, directory: Path | None = None) -> Path:
    """Resolve the single shared Airport fuel-farm PdM artifact path (U3.13.3)."""
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name


def xgboost_rail_signalling_pdm_path(*, directory: Path | None = None) -> Path:
    """Resolve the single shared Rail signalling PdM artifact path (U4.13.3)."""
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / XGBOOST_RAIL_SIGNALLING_PDM_PATH.name


def prophet_rail_traction_load_path(
    asset_id: str,
    *,
    directory: Path | None = None,
) -> Path:
    """Resolve per-TRAC Rail Prophet artifact path (safe filename)."""
    safe = str(asset_id).replace("/", "_").replace("\\", "_").strip()
    if not safe:
        raise ValueError("asset_id is required for Rail Prophet artifact path")
    base = directory if directory is not None else ARTIFACT_DIR
    return Path(base) / PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE.format(
        asset_id=safe
    )


ARTIFACT_NAMES = {
    "prophet_water": PROPHET_WATER_PATH.name,
    "pump_xgboost": PUMP_XGBOOST_PATH.name,
    "transformer_xgboost": TRANSFORMER_XGBOOST_PATH.name,
    "prophet_power_load": PROPHET_POWER_LOAD_PATH.name,
    "gas_xgboost": GAS_XGBOOST_PATH.name,
    "prophet_gas_demand": PROPHET_GAS_DEMAND_PATH.name,
    "prophet_road_congestion": PROPHET_ROAD_CONGESTION_ARTIFACT_TEMPLATE,
    "prophet_buildings_hvac_load": PROPHET_BUILDINGS_HVAC_LOAD_ARTIFACT_TEMPLATE,
    "xgboost_buildings_hvac_pdm": XGBOOST_BUILDINGS_HVAC_PDM_PATH.name,
    "prophet_renewables_active_power": PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE,
    "xgboost_renewables_inverter_pdm": XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name,
    "prophet_airport_hvac_load": PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE,
    "xgboost_airport_fuel_farm_pdm": XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name,
    "prophet_rail_traction_load": PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE,
    "xgboost_rail_signalling_pdm": XGBOOST_RAIL_SIGNALLING_PDM_PATH.name,
}

__all__ = [
    "ARTIFACT_DIR",
    "ARTIFACT_NAMES",
    "PROPHET_WATER_PATH",
    "PUMP_XGBOOST_PATH",
    "TRANSFORMER_XGBOOST_PATH",
    "PROPHET_POWER_LOAD_PATH",
    "GAS_XGBOOST_PATH",
    "PROPHET_GAS_DEMAND_PATH",
    "PROPHET_ROAD_CONGESTION_ARTIFACT_TEMPLATE",
    "PROPHET_BUILDINGS_HVAC_LOAD_ARTIFACT_TEMPLATE",
    "XGBOOST_BUILDINGS_HVAC_PDM_PATH",
    "PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE",
    "XGBOOST_RENEWABLES_INVERTER_PDM_PATH",
    "PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE",
    "XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH",
    "PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE",
    "XGBOOST_RAIL_SIGNALLING_PDM_PATH",
    "prophet_road_congestion_path",
    "prophet_buildings_hvac_load_path",
    "xgboost_buildings_hvac_pdm_path",
    "prophet_renewables_active_power_path",
    "xgboost_renewables_inverter_pdm_path",
    "prophet_airport_hvac_load_path",
    "xgboost_airport_fuel_farm_pdm_path",
    "prophet_rail_traction_load_path",
    "xgboost_rail_signalling_pdm_path",
]
