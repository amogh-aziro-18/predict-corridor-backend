"""Synthetic POC technician roster — single registry with utility domains.

Fictional demo identities. IDs are stable. Existing Water/Power TEC-* IDs must not change.
``utility_kinds`` associates each technician with one or more utilities
(water, power, gas, communications, road, buildings, renewables, airport, and/or rail).
Roles are POC demo labels — not certified credentials or plant titles.

Buildings specialists use TEC-B-BLD-* (not TEC-B-01…04) because Water already
owns TEC-B-01 / TEC-B-02 — same disambiguation pattern as Communications
TEC-C-COM-* vs Water TEC-C-*.

Renewables specialists use TEC-REN-01…04 (specialist-only). Airport specialists
use TEC-APT-01…04 (specialist-only). Rail specialists use TEC-RL-01…04
(specialist-only). Do **not** add ``renewables``, ``airport``, or ``rail``
to TEC-M-01 multi-domain qualification.
"""

from __future__ import annotations

from typing import Any

from app.domain.enums import TechnicianAvailability

TECHNICIANS: list[dict[str, Any]] = [
    # --- Water (legacy TEC-* IDs preserved) ---
    {
        "id": "TEC-A-01",
        "name": "Arjun Mehta",
        "role": "Hydraulics Specialist",
        "primary_zone_id": "zone-a",
        "skills": ["hydraulics", "pumps", "valves"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-A-02",
        "name": "Neha Rao",
        "role": "Instrumentation Technician",
        "primary_zone_id": "zone-a",
        "skills": ["instrumentation", "scada", "electrical"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-B-01",
        "name": "Rohan Iyer",
        "role": "Pump Maintenance Technician",
        "primary_zone_id": "zone-b",
        "skills": ["pumps", "hydraulics", "electrical"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-B-02",
        "name": "Kavya Nair",
        "role": "Field Operations Technician",
        "primary_zone_id": "zone-b",
        "skills": ["valves", "instrumentation"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.EN_ROUTE.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-C-01",
        "name": "Vikram Menon",
        "role": "SCADA Technician",
        "primary_zone_id": "zone-c",
        "skills": ["scada", "electrical", "instrumentation"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-C-02",
        "name": "Ananya Shah",
        "role": "Hydraulics Crew Lead",
        "primary_zone_id": "zone-c",
        "skills": ["hydraulics", "pumps", "valves"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-D-01",
        "name": "Rahul Desai",
        "role": "Electrical Technician",
        "primary_zone_id": "zone-d",
        "skills": ["electrical", "instrumentation", "scada"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.OFF_SHIFT.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-D-02",
        "name": "Priya Kapoor",
        "role": "Valve & Distribution Technician",
        "primary_zone_id": "zone-d",
        "skills": ["valves", "hydraulics"],
        "utility_kinds": ["water"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Power specialists (new stable IDs) ---
    {
        "id": "TEC-P-01",
        "name": "Sanjay Krishnan",
        "role": "Transformer Maintenance Technician",
        "primary_zone_id": "zone-a",
        "skills": ["transformers", "oil_analysis", "thermal"],
        "utility_kinds": ["power"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-P-02",
        "name": "Meera Joshi",
        "role": "Substation Electrical Technician",
        "primary_zone_id": "zone-b",
        "skills": ["substations", "switchgear", "electrical"],
        "utility_kinds": ["power"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-P-03",
        "name": "Dev Patel",
        "role": "Power Distribution Technician",
        "primary_zone_id": "zone-c",
        "skills": ["feeders", "distribution", "protection"],
        "utility_kinds": ["power"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-P-04",
        "name": "Isha Reddy",
        "role": "Protection & Instrumentation Technician",
        "primary_zone_id": "zone-d",
        "skills": ["protection", "instrumentation", "relays"],
        "utility_kinds": ["power"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Gas specialists (stable TEC-G-* IDs; POC roles, not certified credentials) ---
    {
        "id": "TEC-G-01",
        "name": "Karthik Balan",
        "role": "Gas Systems Technician",
        "primary_zone_id": "zone-a",
        "skills": ["gas_distribution", "pressure_control", "leak_survey"],
        "utility_kinds": ["gas"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-G-02",
        "name": "Sneha Varma",
        "role": "Compressor Technician",
        "primary_zone_id": "zone-b",
        "skills": ["compressors", "vibration", "mechanical"],
        "utility_kinds": ["gas"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-G-03",
        "name": "Aditya Nambiar",
        "role": "Gas Distribution Technician",
        "primary_zone_id": "zone-c",
        "skills": ["gas_distribution", "regulators", "flow_balance"],
        "utility_kinds": ["gas"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-G-04",
        "name": "Lakshmi Krishnan",
        "role": "Instrumentation / Valve Technician",
        "primary_zone_id": "zone-d",
        "skills": ["valves", "instrumentation", "actuators"],
        "utility_kinds": ["gas"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Communications specialists (stable TEC-C-* IDs; POC roles) ---
    {
        "id": "TEC-C-COM-01",
        "name": "Hari Venkatesh",
        "role": "Network / Communications Technician",
        "primary_zone_id": "zone-a",
        "skills": ["edge_pop", "link_diagnostics", "packet_analysis"],
        "utility_kinds": ["communications"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-C-COM-02",
        "name": "Fatima Qureshi",
        "role": "Fiber / Link Technician",
        "primary_zone_id": "zone-b",
        "skills": ["fiber", "link_restoration", "path_tracing"],
        "utility_kinds": ["communications"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-C-COM-03",
        "name": "Nikhil Agarwal",
        "role": "Communications Infrastructure Technician",
        "primary_zone_id": "zone-c",
        "skills": ["cabinet", "power_draw", "thermal"],
        "utility_kinds": ["communications"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-C-COM-04",
        "name": "Riya Sengupta",
        "role": "IoT Gateway Technician",
        "primary_zone_id": "zone-d",
        "skills": ["iot_gateway", "field_radio", "edge_devices"],
        "utility_kinds": ["communications"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Road specialists (stable TEC-R-* IDs; POC roles) ---
    {
        "id": "TEC-R-01",
        "name": "Amit Kulkarni",
        "role": "Road Segment Technician",
        "primary_zone_id": "zone-a",
        "skills": ["pavement", "congestion_response", "lane_control"],
        "utility_kinds": ["road"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-R-02",
        "name": "Deepa Menon",
        "role": "Junction Operations Technician",
        "primary_zone_id": "zone-b",
        "skills": ["signal_ops", "junction_control", "lane_availability"],
        "utility_kinds": ["road"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-R-03",
        "name": "Suresh Pillai",
        "role": "Pavement / Surface Technician",
        "primary_zone_id": "zone-c",
        "skills": ["surface_condition", "pavement", "field_inspection"],
        "utility_kinds": ["road"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-R-04",
        "name": "Anjali Bose",
        "role": "Traffic Operations Technician",
        "primary_zone_id": "zone-d",
        "skills": ["traffic_ops", "incident_response", "lane_control"],
        "utility_kinds": ["road"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Buildings specialists (stable TEC-B-BLD-* IDs; POC roles) ---
    # Water already owns TEC-B-01 / TEC-B-02 — do not reuse those IDs.
    {
        "id": "TEC-B-BLD-01",
        "name": "Naveen Krishnan",
        "role": "HVAC Systems Technician",
        "primary_zone_id": "zone-a",
        "skills": ["hvac", "space_temp", "plant_load"],
        "utility_kinds": ["buildings"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-B-BLD-02",
        "name": "Shreya Iyer",
        "role": "Fire Panel Technician",
        "primary_zone_id": "zone-b",
        "skills": ["fire_panel", "life_safety", "verification"],
        "utility_kinds": ["buildings"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-B-BLD-03",
        "name": "Gopal Nair",
        "role": "Facilities Block Technician",
        "primary_zone_id": "zone-c",
        "skills": ["facilities", "admin_block", "field_inspection"],
        "utility_kinds": ["buildings"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-B-BLD-04",
        "name": "Meenakshi Rao",
        "role": "Utility Block Technician",
        "primary_zone_id": "zone-d",
        "skills": ["utility_block", "power_draw", "service_up"],
        "utility_kinds": ["buildings"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Renewables specialists (stable TEC-REN-* IDs; POC roles) ---
    # Avoid TEC-B-* / TEC-C-COM-* collisions. Roles are demo labels — not
    # certified plant / grid-code titles.
    {
        "id": "TEC-REN-01",
        "name": "Vikram Shetty",
        "role": "Solar Array Technician",
        "primary_zone_id": "zone-a",
        "skills": ["solar_array", "irradiance", "active_power"],
        "utility_kinds": ["renewables"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-REN-02",
        "name": "Latha Menon",
        "role": "Wind Turbine Technician",
        "primary_zone_id": "zone-b",
        "skills": ["wind_turbine", "wind_speed", "generation"],
        "utility_kinds": ["renewables"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-REN-03",
        "name": "Farhan Qureshi",
        "role": "Inverter Station Technician",
        "primary_zone_id": "zone-c",
        "skills": ["inverter_station", "inverter_efficiency", "inverter_online"],
        "utility_kinds": ["renewables"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-REN-04",
        "name": "Priya Deshmukh",
        "role": "Renewables Field Ops Technician",
        "primary_zone_id": "zone-d",
        "skills": ["renewables_field_ops", "generation_inspection", "site_ops"],
        "utility_kinds": ["renewables"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Airport specialists (stable TEC-APT-* IDs; POC roles) ---
    # Avoid TEC-B-* / TEC-REN-* / TEC-C-COM-* collisions. Roles are demo labels —
    # not airside / ICAO / fuel-QA certified titles.
    {
        "id": "TEC-APT-01",
        "name": "Sameer Kapoor",
        "role": "Airfield Lighting Technician",
        "primary_zone_id": "zone-a",
        "skills": ["airfield_lighting", "lighting_ok", "power_draw"],
        "utility_kinds": ["airport"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-APT-02",
        "name": "Ananya Krishnan",
        "role": "Fuel Systems Technician",
        "primary_zone_id": "zone-b",
        "skills": ["fuel_farm", "fuel_system_ok", "fuel_level"],
        "utility_kinds": ["airport"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-APT-03",
        "name": "Imran Sheikh",
        "role": "Terminal HVAC Technician",
        "primary_zone_id": "zone-c",
        "skills": ["terminal_hvac", "space_temp", "hvac_load"],
        "utility_kinds": ["airport"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-APT-04",
        "name": "Kavya Nair",
        "role": "Apron Drainage Technician",
        "primary_zone_id": "zone-d",
        "skills": ["apron_drainage", "pump_online", "drainage_level"],
        "utility_kinds": ["airport"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # --- Rail specialists (stable TEC-RL-* IDs; POC roles) ---
    # Avoid TEC-B-* / TEC-B-BLD-* / TEC-C-COM-* / TEC-REN-* / TEC-APT-* collisions.
    # Roles are demo labels — NOT RAILWAY / CENELEC / EN 50126 certified titles.
    {
        "id": "TEC-RL-01",
        "name": "Harish Menon",
        "role": "Signalling Cabin Specialist",
        "primary_zone_id": "zone-a",
        "skills": ["signalling_cabin", "signal_ok", "interlocking_ok", "power_draw"],
        "utility_kinds": ["rail"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-RL-02",
        "name": "Meera Banerjee",
        "role": "Traction Substation Specialist",
        "primary_zone_id": "zone-b",
        "skills": [
            "traction_substation",
            "traction_load",
            "voltage_kv",
            "substation_online",
        ],
        "utility_kinds": ["rail"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
    {
        "id": "TEC-RL-03",
        "name": "Farhan Qureshi",
        "role": "Freight Siding / Yard Specialist",
        "primary_zone_id": "zone-c",
        "skills": ["freight_siding", "siding_occupancy", "power_draw"],
        "utility_kinds": ["rail"],
        "availability": TechnicianAvailability.ON_TASK.value,
        "emergency_certified": False,
    },
    {
        "id": "TEC-RL-04",
        "name": "Ishita Rao",
        "role": "Rail Multi-Trade Field Technician",
        "primary_zone_id": "zone-d",
        "skills": [
            "rail_field_ops",
            "signalling_cabin",
            "traction_substation",
            "freight_siding",
        ],
        "utility_kinds": ["rail"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": False,
    },
    # Multi-domain corridor technician (Water + Power + Gas qualification).
    # Communications, Road, Buildings, Renewables, Airport, and Rail remain
    # specialist-qualified for human-in-loop WO path — do not add rail here.
    {
        "id": "TEC-M-01",
        "name": "Omar Siddiqui",
        "role": "Multi-Utility Field Technician",
        "primary_zone_id": "zone-a",
        "skills": ["general", "instrumentation", "field_ops"],
        "utility_kinds": ["water", "power", "gas"],
        "availability": TechnicianAvailability.AVAILABLE.value,
        "emergency_certified": True,
    },
]

WATER_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["water"]
)
POWER_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["power"]
)
GAS_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["gas"]
)
COMMUNICATIONS_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["communications"]
)
ROAD_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["road"]
)
BUILDINGS_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["buildings"]
)
RENEWABLES_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["renewables"]
)
AIRPORT_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["airport"]
)
RAIL_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if t["utility_kinds"] == ["rail"]
)
MULTI_UTILITY_TECHNICIAN_IDS: tuple[str, ...] = tuple(
    t["id"] for t in TECHNICIANS if len(t.get("utility_kinds") or []) > 1
)
