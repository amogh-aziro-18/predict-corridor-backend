"""Explicit POC dependency assumptions for cross-utility simulation
(Phase 16.0 + Stage 7.1 Road + U1.10 Buildings + U2.10 Renewables + U3.10 Airport
+ U4.10 Rail).

These edges are configuration — NOT discovered infrastructure facts.
They are not inferred from zone co-location, asset type, naming, or profile kW ratings.

Semantics: source --supplies--> target  means  target depends on source.

Road (Stage 7.1): Power → Road edges. Road is dependent-only — never a SUPPLIES source.
Buildings (U1.10): Power → Buildings edges. Buildings is dependent-only — never a SUPPLIES source.
Renewables (U2.10): Power → Renewables inverter edges. Renewables is dependent-only —
never a SUPPLIES source (no INV→FDR reverse / SOL/WT mesh in this phase).
Airport (U3.10): Power → Airport + Water → Airport terminal edges (zones A + C).
Airport is dependent-only — never a SUPPLIES source (no RWY/FUEL/APR mesh, no
Airport→Power/Water reverse, no Zone B/D edges in this phase).
Rail (U4.10): Power → Rail Traction + Signalling edges (zones A + C). Rail is
dependent-only — never a SUPPLIES source (no SID mesh, no Rail→Power reverse,
no Water→Rail, no Zone B/D edges in this phase).
"""

from __future__ import annotations

from typing import Any

from app.domain.enums import DependencyType

# Shared honesty note for API surfaces (not stored on AssetDependency rows).
DEPENDENCY_ASSUMPTION_DISCLAIMER = (
    "Illustrative POC dependency assumption — not verified physical electrical topology. "
    "Edges are seed configuration for cross-utility simulation only."
)

# Explicit POC dependency assumptions for cross-utility simulation.
DEPENDENCY_EDGES: list[dict[str, Any]] = [
    {
        "id": "DEP-POC-001",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "PMP-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": DEPENDENCY_ASSUMPTION_DISCLAIMER,
        # Explicit POC assumption: Zone A feeder supplies Zone A high-lift pump.
    },
    {
        "id": "DEP-POC-002",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "CMP-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": DEPENDENCY_ASSUMPTION_DISCLAIMER,
        # Explicit POC assumption: Zone A feeder supplies Zone A gas compressor.
    },
    {
        "id": "DEP-POC-003",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "PMP-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": DEPENDENCY_ASSUMPTION_DISCLAIMER,
        # Explicit POC assumption: Zone C feeder supplies Zone C pump (second Power→Water).
    },
    {
        "id": "DEP-POC-004",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "POP-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": DEPENDENCY_ASSUMPTION_DISCLAIMER,
        # POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone A feeder electrically supplies Zone A Edge PoP (aggregation hut).
        # Electrical SUPPLIES only — do NOT use SUPPLIES for Communications→Water/Power/Gas.
    },
    {
        "id": "DEP-POC-005",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "RD-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Road dependency (Zone A feeder supplies Zone A road segment) — "
            "not verified physical electrical topology. Road is dependent-only."
        ),
        # Stage 7.1 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone A feeder illustratively supplies Zone A road segment (lighting / ITS narrative).
        # Road must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-006",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "RD-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Road dependency (Zone C feeder supplies Zone C road segment) — "
            "not verified physical electrical topology. Road is dependent-only."
        ),
        # Stage 7.1 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone C feeder illustratively supplies Zone C road segment (mirrors Power→Water Zone C).
        # Road must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-007",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "HVAC-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Buildings dependency (Zone A feeder supplies Zone A HVAC plant) — "
            "not verified physical electrical topology. Buildings is dependent-only."
        ),
        # U1.10 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone A feeder illustratively supplies Zone A HVAC plant.
        # Buildings must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-008",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "HVAC-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Buildings dependency (Zone C feeder supplies Zone C HVAC plant) — "
            "not verified physical electrical topology. Buildings is dependent-only."
        ),
        # U1.10 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone C feeder illustratively supplies Zone C HVAC plant (abnormal-zone demo).
        # Buildings must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-009",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "INV-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Renewables dependency (Zone A feeder supplies Zone A "
            "inverter station) — not verified physical electrical topology. Renewables is "
            "dependent-only / never a SUPPLIES source."
        ),
        # U2.10 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone A feeder illustratively supplies Zone A inverter (grid-following / station supply).
        # Renewables must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-010",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "INV-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Renewables dependency (Zone C feeder supplies Zone C "
            "inverter station) — not verified physical electrical topology. Renewables is "
            "dependent-only / never a SUPPLIES source."
        ),
        # U2.10 POC ASSUMPTION — NOT a discovered real-world electrical topology.
        # Zone C feeder illustratively supplies Zone C inverter (abnormal-zone demo).
        # Renewables must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-011",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "TRM-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Airport dependency (Zone A feeder supplies Zone A "
            "terminal HVAC) — not verified facility topology. Airport is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U3.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone A feeder illustratively supplies Zone A Airport terminal HVAC.
        # Airport must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-012",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "TRM-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Airport dependency (Zone C feeder supplies Zone C "
            "terminal HVAC) — not verified facility topology. Airport is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U3.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone C feeder illustratively supplies Zone C Airport terminal HVAC.
        # Airport must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-013",
        "source_asset_id": "PMP-A-01",
        "target_asset_id": "TRM-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Water→Airport dependency (Zone A pump supplies Zone A "
            "terminal) — not verified facility topology. Airport is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U3.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone A high-lift pump illustratively supplies Zone A Airport terminal.
        # Airport must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-014",
        "source_asset_id": "PMP-C-01",
        "target_asset_id": "TRM-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Water→Airport dependency (Zone C pump supplies Zone C "
            "terminal) — not verified facility topology. Airport is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U3.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone C pump illustratively supplies Zone C Airport terminal.
        # Airport must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-015",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "TRAC-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Rail dependency (Zone A feeder supplies Zone A "
            "traction substation) — not verified facility topology. Rail is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U4.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone A feeder illustratively supplies Zone A Rail traction substation.
        # Rail must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-016",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "TRAC-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Rail dependency (Zone C feeder supplies Zone C "
            "traction substation) — not verified facility topology. Rail is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U4.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone C feeder illustratively supplies Zone C Rail traction substation.
        # Rail must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-017",
        "source_asset_id": "FDR-A-01",
        "target_asset_id": "SIG-A-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Rail dependency (Zone A feeder supplies Zone A "
            "signalling cabin) — not verified facility topology. Rail is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U4.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone A feeder illustratively supplies Zone A Rail signalling cabin.
        # Rail must remain a SUPPLIES target only — never a SUPPLIES source.
    },
    {
        "id": "DEP-POC-018",
        "source_asset_id": "FDR-C-01",
        "target_asset_id": "SIG-C-01",
        "dependency_type": DependencyType.SUPPLIES.value,
        "enabled": True,
        "assumption_note": (
            "Illustrative POC Power→Rail dependency (Zone C feeder supplies Zone C "
            "signalling cabin) — not verified facility topology. Rail is dependent-only / "
            "never a SUPPLIES source."
        ),
        # U4.10 POC ASSUMPTION — NOT verified facility topology.
        # Zone C feeder illustratively supplies Zone C Rail signalling cabin.
        # Rail must remain a SUPPLIES target only — never a SUPPLIES source.
    },
]

EXPECTED_DEPENDENCY_COUNT = len(DEPENDENCY_EDGES)

# Fast lookup for API enrichment (id → assumption_note).
ASSUMPTION_NOTE_BY_EDGE_ID: dict[str, str] = {
    str(edge["id"]): str(edge.get("assumption_note") or DEPENDENCY_ASSUMPTION_DISCLAIMER)
    for edge in DEPENDENCY_EDGES
}
