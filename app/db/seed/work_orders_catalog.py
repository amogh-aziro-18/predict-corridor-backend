"""POC work-order seed — small open queue for Operations demos.

All rows start as status=open with no assignee so operators can demonstrate
assign → in_progress → completed → closed via WorkOrderService.
"""

from __future__ import annotations

from typing import Any

from app.domain.enums import WorkOrderSource, WorkOrderStatus

# Stable IDs for idempotent merge. Asset IDs must exist in Water / Road /
# Buildings / Renewables / Airport seed catalogs.
WORK_ORDERS: list[dict[str, Any]] = [
    {
        "id": "WO-SEED-001",
        "asset_id": "PMP-C-01",
        "title": "Inspect pump after pressure excursion",
        "description": "POC seed work order — open queue item for Zone C pump.",
        "priority": "high",
    },
    {
        "id": "WO-SEED-002",
        "asset_id": "TNK-A-01",
        "title": "Tank level sensor verification",
        "description": "POC seed work order — open queue item for Zone A tank.",
        "priority": "medium",
    },
    {
        "id": "WO-SEED-003",
        "asset_id": "PMP-B-01",
        "title": "Pump vibration follow-up inspection",
        "description": "POC seed work order — open queue item for Zone B pump.",
        "priority": "medium",
    },
    {
        "id": "WO-SEED-004",
        "asset_id": "RD-C-01",
        "title": "Congestion / segment inspection follow-up",
        "description": "POC seed work order — open queue item for Zone C road segment.",
        "priority": "high",
    },
    {
        "id": "WO-SEED-005",
        "asset_id": "JCT-A-01",
        "title": "Junction capacity / signal follow-up",
        "description": "POC seed work order — open queue item for Zone A road junction.",
        "priority": "medium",
    },
    {
        "id": "WO-SEED-006",
        "asset_id": "HVAC-C-01",
        "title": "HVAC load / plant inspection follow-up",
        "description": "POC seed work order — open queue item for Zone C HVAC plant.",
        "priority": "high",
    },
    {
        "id": "WO-SEED-007",
        "asset_id": "FIRE-A-01",
        "title": "Fire panel verification follow-up",
        "description": "POC seed work order — open queue item for Zone A fire panel.",
        "priority": "medium",
    },
    {
        "id": "WO-SEED-008",
        "asset_id": "INV-C-01",
        "title": "Inverter / efficiency follow-up",
        "description": (
            "POC seed work order — open queue item for Zone C inverter station "
            "(efficiency / online path). Human-initiated only."
        ),
        "priority": "high",
    },
    {
        "id": "WO-SEED-009",
        "asset_id": "SOL-A-01",
        "title": "Solar generation inspection follow-up",
        "description": (
            "POC seed work order — open queue item for Zone A solar array "
            "(generation inspection). Human-initiated only."
        ),
        "priority": "medium",
    },
    {
        "id": "WO-SEED-010",
        "asset_id": "FUEL-C-01",
        "title": "Fuel farm / system inspection follow-up",
        "description": (
            "POC seed work order — open queue item for Zone C fuel farm "
            "(fuel level / system path). Human-initiated only."
        ),
        "priority": "high",
    },
    {
        "id": "WO-SEED-011",
        "asset_id": "RWY-A-01",
        "title": "Airfield lighting verification follow-up",
        "description": (
            "POC seed work order — open queue item for Zone A airfield lighting "
            "(lighting_ok / power path). Human-initiated only."
        ),
        "priority": "medium",
    },
    {
        "id": "WO-SEED-012",
        "asset_id": "SIG-C-01",
        "title": "Signalling cabin inspection follow-up",
        "description": (
            "POC seed work order — open queue item for Zone C signalling cabin "
            "(signal_ok / interlocking path). Human-initiated only. "
            "POC ASSUMPTION — NOT CENELEC / EN 50126 CERTIFIED."
        ),
        "priority": "high",
    },
    {
        "id": "WO-SEED-013",
        "asset_id": "SID-A-01",
        "title": "Freight siding occupancy follow-up",
        "description": (
            "POC seed work order — open queue item for Zone A freight siding "
            "(siding_occupancy / power path). Human-initiated only. "
            "POC ASSUMPTION — NOT CENELEC / EN 50126 CERTIFIED."
        ),
        "priority": "medium",
    },
]

SEED_WORK_ORDER_STATUS = WorkOrderStatus.OPEN.value
SEED_WORK_ORDER_SOURCE = WorkOrderSource.MANUAL.value
SEED_CREATED_BY = "db-seed"
