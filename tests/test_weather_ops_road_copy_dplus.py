"""Phase D+ — Weather↔ops Road OI copy (weather ≠ health).

Extends existing weather_* / environment_* drafts with Road ops-risk language.
Does not add road_weather_* codes. Does not mutate rule health.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.services.operational_intelligence_service import OperationalIntelligenceService

_ROAD_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "road" / "health.py"
)


def _seed() -> None:
    seed_all()


def test_precip_and_adverse_mention_road_and_mutate_honesty() -> None:
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        assert oi._road_in_scope() is True

        precip_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="high",
            ),
            "Current",
            "corridor-wide",
        )
        assert "road" in precip_text.lower()
        assert (
            "surface" in precip_text.lower()
            or "flood" in precip_text.lower()
            or "congestion" in precip_text.lower()
        )
        assert "mutate" in precip_text.lower() and "road" in precip_text.lower()

        adverse_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="weather_code"),
                severity="high",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "road" in adverse_text.lower()
        assert (
            "driving" in adverse_text.lower()
            or "surface" in adverse_text.lower()
        )
        assert "mutate" in adverse_text.lower()

        precip_note = oi._road_ops_risk_note(signal_type="precipitation")
        assert "road ops-risk" in precip_note.lower()
        assert "flood" in precip_note.lower() or "congestion" in precip_note.lower()
        assert "mutate rule-based" in precip_note.lower()
        assert "road health" in precip_note.lower()

        code_note = oi._road_ops_risk_note(signal_type="weather_code")
        assert "adverse" in code_note.lower() or "driving" in code_note.lower()
        assert "must not mutate" in code_note.lower()

        env_text = oi._environment_recommendation_action(
            signal_type="aqi",
            severity="high",
            timing="Current",
            scope_label="corridor-wide",
            is_aqi=True,
        )
        assert "road ops risk" in env_text.lower()
        assert "mutate rule-based road health" in env_text.lower()
    finally:
        db.close()


def test_codes_stay_weather_and_environment_not_road_weather() -> None:
    """Draft builder still uses weather_* / environment_* — not road_weather_*."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="medium",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "road_weather" not in text
        assert "weather_precipitation" not in text  # action text, not a code

        # Description notes attach to drafts; rule_code identity remains weather_*.
        draft = oi._weather_signal_to_draft(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                observation_kind=SimpleNamespace(value="current"),
                zone_id=None,
                measured_value=12.0,
                unit="mm",
                severity="high",
                threshold_rule="precipitation_mm >= 10.0",
                source="open-meteo",
                observed_at=SimpleNamespace(isoformat=lambda: "2026-11-26T12:00:00+00:00"),
            ),
            SimpleNamespace(static_metadata_context=None),
        )
        assert draft is not None
        assert draft.rule_code.startswith("weather_")
        assert "road_weather" not in draft.rule_code
        assert "Road ops-risk" in draft.description
        assert "must not mutate rule-based Road health" in draft.description
    finally:
        db.close()


def test_road_out_of_scope_empty_note() -> None:
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        with patch.object(oi, "_road_in_scope", return_value=False):
            assert oi._road_ops_risk_note(signal_type="precipitation") == ""
            text = oi._weather_recommendation_action(
                SimpleNamespace(
                    signal_type=SimpleNamespace(value="precipitation"),
                    severity="high",
                ),
                "Current",
                "corridor-wide",
            )
            # Peers may still mention airport/rail/renewables; Road clause absent.
            assert "mutate Road health" not in text
            assert "road surface water" not in text.lower()
    finally:
        db.close()


def test_peers_still_mention_airport_rail_renewables() -> None:
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        assert oi._airport_in_scope() is True
        assert oi._rail_in_scope() is True
        assert oi._renewables_in_scope() is True

        text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="high",
            ),
            "Current",
            "corridor-wide",
        )
        assert "airport" in text.lower()
        assert "rail" in text.lower()
        assert "renewables" in text.lower() or "solar" in text.lower()
        assert "road" in text.lower()

        assert "Airport" in oi._airport_ops_risk_note(signal_type="precipitation")
        assert "Rail" in oi._rail_ops_risk_note(signal_type="precipitation")
        assert "Renewables" in oi._renewables_generation_risk_note()
    finally:
        db.close()


def test_road_health_module_no_weather_imports() -> None:
    source = _ROAD_HEALTH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_substr = (
        "weather",
        "open_meteo",
        "environment",
        "aqi",
        "WeatherService",
        "OpenMeteo",
        "alert_producer",
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                names = [node.module or ""] + [a.name for a in node.names]
            joined = " ".join(names).lower()
            for bad in forbidden_substr:
                assert bad.lower() not in joined, f"forbidden import touch: {names}"
