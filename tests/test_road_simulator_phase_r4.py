"""Phase R4 — Road simulator temporal telemetry + sticky incident FSM."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Telemetry
from app.simulator.road.asset_simulator import RoadAssetSimulator
from app.simulator.road.scenarios import (
    MIXED_ZONE_BEHAVIOR,
    RoadScenarioMode,
    ZoneRoadBehavior,
    resolve_zone_behavior,
)
from app.simulator.road.telemetry_generator import (
    INCIDENT_ENTER_INTENSITY,
    INCIDENT_LANE_AVAILABILITY,
    JUNCTION_METRICS,
    MIN_INCIDENT_DWELL_TICKS,
    MIN_RECOVER_DWELL_TICKS,
    SEGMENT_METRICS,
    RoadTelemetryGenerator,
    TrafficPathState,
)
from app.utilities.road.metrics import ROAD_METRICS
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS

_SEGMENT_IDS = tuple(a for a in ROAD_ASSET_IDS if a.startswith("RD-"))
_JUNCTION_IDS = tuple(a for a in ROAD_ASSET_IDS if a.startswith("JCT-"))

_BOUNDS = {
    "avg_speed_kmh": (5.0, 80.0),
    "traffic_volume_vph": (0.0, 3000.0),
    "congestion_index": (0.0, 1.0),
    "surface_condition_index": (0.0, 100.0),
    "lane_availability": (0.0, 1.0),
}


def _segment_baselines(*, zone: str = "zone-a") -> dict[str, float]:
    speed = 48.0 if zone in {"zone-a", "zone-b"} else 42.0
    volume = 900.0 if zone in {"zone-a", "zone-b"} else 1100.0
    congestion = 0.25 if zone in {"zone-a", "zone-b"} else 0.35
    surface = 88.0 if zone in {"zone-a", "zone-b"} else 80.0
    return {
        "avg_speed_kmh": speed,
        "traffic_volume_vph": volume,
        "congestion_index": congestion,
        "surface_condition_index": surface,
        "lane_availability": 1.0,
    }


def _junction_baselines(*, zone: str = "zone-a") -> dict[str, float]:
    return {"lane_availability": 1.0 if zone in {"zone-a", "zone-b"} else 0.95}


def _drive_to_incident(
    gen: RoadTelemetryGenerator,
    *,
    asset_id: str = "RD-C-01",
    asset_type: str = "road_segment",
    zone_id: str = "zone-c",
) -> list[dict[str, float]]:
    """Force incident entry and collect ticks through recovery."""
    baselines = _segment_baselines(zone=zone_id)
    series: list[dict[str, float]] = []
    for i in range(1, 40):
        intensity = min(1.0, INCIDENT_ENTER_INTENSITY + 0.01) if i >= 3 else min(1.0, 0.2 * i)
        gen.set_zone_intensity(zone_id, intensity)
        values = gen.tick_metrics(
            asset_id=asset_id,
            asset_type=asset_type,
            zone_id=zone_id,
            behavior=ZoneRoadBehavior.DEGRADING,
            intensity=gen.zone_intensity(zone_id),
            baselines=baselines,
        )
        series.append(values)
        if gen.traffic_state(asset_id) == TrafficPathState.CLEAR and any(
            s["lane_availability"] <= INCIDENT_LANE_AVAILABILITY + 0.05 for s in series
        ):
            break
    return series


# ---------------------------------------------------------------------------
# A. Scenarios / asset coverage
# ---------------------------------------------------------------------------


def test_mixed_zone_behavior_mapping() -> None:
    assert resolve_zone_behavior(RoadScenarioMode.MIXED, "zone-a") == ZoneRoadBehavior.NORMAL
    assert resolve_zone_behavior(RoadScenarioMode.MIXED, "zone-b") == ZoneRoadBehavior.NORMAL
    assert resolve_zone_behavior(RoadScenarioMode.MIXED, "zone-c") == ZoneRoadBehavior.DEGRADING
    assert (
        resolve_zone_behavior(RoadScenarioMode.MIXED, "zone-d")
        == ZoneRoadBehavior.STRONG_DEGRADING
    )
    assert set(MIXED_ZONE_BEHAVIOR.keys()) == {"zone-a", "zone-b", "zone-c", "zone-d"}


def test_all_eight_seeded_road_assets_simulate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.NORMAL)
        count = sim.persist_tick()
        # 4 segments × 5 metrics + 4 junctions × 1 metric
        assert count == 24

        assets = db.query(Asset).filter(Asset.utility_kind == "road").all()
        assert {a.id for a in assets} == set(ROAD_ASSET_IDS)
        assert {a.zone_id for a in assets} == {"zone-a", "zone-b", "zone-c", "zone-d"}

        for asset_id in _SEGMENT_IDS:
            keys = {
                r.metric_key
                for r in db.query(Telemetry)
                .filter(Telemetry.sensor_id.like(f"SNS-{asset_id}-%"))
                .all()
            }
            assert keys == set(SEGMENT_METRICS)

        for asset_id in _JUNCTION_IDS:
            keys = {
                r.metric_key
                for r in db.query(Telemetry)
                .filter(Telemetry.sensor_id.like(f"SNS-{asset_id}-%"))
                .all()
            }
            assert keys == set(JUNCTION_METRICS)
    finally:
        db.close()


def test_only_road_assets_selected() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=7, mode=RoadScenarioMode.MIXED)
        seen: set[str] = set()
        kinds: set[str] = set()
        for _topic, _payload, asset_id, utility_kind in sim.iter_messages():
            seen.add(asset_id)
            kinds.add(utility_kind)
        assert kinds == {"road"}
        assert seen == set(ROAD_ASSET_IDS)
        assert not any(a.startswith(("POP-", "GW-", "WTR-", "PWR-", "GAS-")) for a in seen)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# B/C. Metric coverage and correctness
# ---------------------------------------------------------------------------


def test_tick_emits_twenty_four_points() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=3, mode=RoadScenarioMode.MIXED)
        messages = sim.run_once_json()
        assert len(messages) == 24
    finally:
        db.close()


def test_junctions_only_generate_lane_availability() -> None:
    gen = RoadTelemetryGenerator(seed=9)
    vals = gen.tick_metrics(
        asset_id="JCT-A-01",
        asset_type="junction",
        zone_id="zone-a",
        behavior=ZoneRoadBehavior.NORMAL,
        intensity=0.0,
        baselines=_junction_baselines(),
    )
    assert set(vals.keys()) == {"lane_availability"}


def test_units_match_metric_catalog() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=5, mode=RoadScenarioMode.NORMAL)
        for _topic, payload, _aid, _kind in sim.iter_messages():
            key = payload["metric_key"]
            assert payload["unit"] == ROAD_METRICS[key]["unit"]
    finally:
        db.close()


def test_no_nan_or_out_of_bounds() -> None:
    gen = RoadTelemetryGenerator(seed=1)
    baselines = _segment_baselines(zone="zone-d")
    for i in range(30):
        intensity = min(1.0, 0.1 * i)
        vals = gen.tick_metrics(
            asset_id="RD-D-01",
            asset_type="road_segment",
            zone_id="zone-d",
            behavior=ZoneRoadBehavior.STRONG_DEGRADING,
            intensity=intensity,
            baselines=baselines,
        )
        assert set(vals.keys()) == set(SEGMENT_METRICS)
        for key, value in vals.items():
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not math.isnan(value)
            low, high = _BOUNDS[key]
            assert low <= value <= high


def test_seeded_runs_are_reproducible() -> None:
    g1 = RoadTelemetryGenerator(seed=7)
    g2 = RoadTelemetryGenerator(seed=7)
    baselines = _segment_baselines(zone="zone-c")
    seq1: list[dict[str, float]] = []
    seq2: list[dict[str, float]] = []
    for i in range(1, 10):
        intensity = min(1.0, 0.1 * i)
        seq1.append(
            g1.tick_metrics(
                asset_id="RD-C-01",
                asset_type="road_segment",
                zone_id="zone-c",
                behavior=ZoneRoadBehavior.DEGRADING,
                intensity=intensity,
                baselines=baselines,
            )
        )
        seq2.append(
            g2.tick_metrics(
                asset_id="RD-C-01",
                asset_type="road_segment",
                zone_id="zone-c",
                behavior=ZoneRoadBehavior.DEGRADING,
                intensity=intensity,
                baselines=baselines,
            )
        )
    assert seq1 == seq2


# ---------------------------------------------------------------------------
# D. Scenario behaviour
# ---------------------------------------------------------------------------


def test_normal_mode_stays_near_nominal() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.NORMAL)
        for _ in range(10):
            sim.persist_tick()

        row = (
            db.query(Telemetry)
            .filter(
                Telemetry.sensor_id == "SNS-RD-A-01-avg_speed_kmh",
                Telemetry.metric_key == "avg_speed_kmh",
            )
            .order_by(Telemetry.recorded_at.desc(), Telemetry.id.desc())
            .first()
        )
        assert row is not None
        # Zone A nominal speed is 48 — stay in a calm band.
        assert 35.0 <= float(row.value) <= 60.0

        cong = (
            db.query(Telemetry)
            .filter(
                Telemetry.sensor_id == "SNS-RD-A-01-congestion_index",
                Telemetry.metric_key == "congestion_index",
            )
            .order_by(Telemetry.recorded_at.desc(), Telemetry.id.desc())
            .first()
        )
        assert cong is not None
        assert float(cong.value) < 0.55
    finally:
        db.close()


def test_degrading_mode_raises_volume_and_congestion() -> None:
    gen = RoadTelemetryGenerator(seed=11)
    baselines = _segment_baselines(zone="zone-c")
    volumes: list[float] = []
    congestions: list[float] = []
    speeds: list[float] = []
    for i in range(1, 16):
        intensity = min(1.0, 0.08 * i)
        vals = gen.tick_metrics(
            asset_id="RD-C-01",
            asset_type="road_segment",
            zone_id="zone-c",
            behavior=ZoneRoadBehavior.DEGRADING,
            intensity=intensity,
            baselines=baselines,
        )
        # Sample while still CLEAR/PRESSURE (before incident clamps).
        if gen.traffic_state("RD-C-01") in {
            TrafficPathState.CLEAR,
            TrafficPathState.PRESSURE,
        }:
            volumes.append(vals["traffic_volume_vph"])
            congestions.append(vals["congestion_index"])
            speeds.append(vals["avg_speed_kmh"])
    assert len(volumes) >= 5
    assert volumes[-1] > volumes[0]
    assert congestions[-1] >= congestions[0]
    assert speeds[-1] <= speeds[0] + 1.0


def test_mixed_mode_differentiates_calm_and_pressure_zones() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.MIXED)
        for _ in range(12):
            sim.persist_tick()

        assert sim.generator.zone_intensity("zone-d") > sim.generator.zone_intensity("zone-a")
        assert sim.generator.zone_intensity("zone-a") == 0.0
        assert sim.generator.zone_intensity("zone-b") == 0.0
    finally:
        db.close()


def test_incident_persists_for_configured_dwell() -> None:
    gen = RoadTelemetryGenerator(seed=3)
    series = _drive_to_incident(gen)
    low_lane = [
        i
        for i, v in enumerate(series)
        if v["lane_availability"] <= INCIDENT_LANE_AVAILABILITY + 0.02
    ]
    assert low_lane, "expected at least one incident/recovery tick with reduced lanes"
    longest = 1
    cur = 1
    for i in range(1, len(series)):
        low = series[i]["lane_availability"] <= INCIDENT_LANE_AVAILABILITY + 0.15
        prev = series[i - 1]["lane_availability"] <= INCIDENT_LANE_AVAILABILITY + 0.15
        if low and prev:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 1
    assert longest >= MIN_INCIDENT_DWELL_TICKS


def test_recovery_is_gradual() -> None:
    gen = RoadTelemetryGenerator(seed=21)
    baselines = _segment_baselines(zone="zone-b")
    recovering_lane: list[float] = []
    recovering_speed: list[float] = []
    for _ in range(50):
        gen.set_zone_intensity("zone-b", 0.9)
        vals = gen.tick_metrics(
            asset_id="RD-B-01",
            asset_type="road_segment",
            zone_id="zone-b",
            behavior=ZoneRoadBehavior.DEGRADING,
            intensity=gen.zone_intensity("zone-b"),
            baselines=baselines,
        )
        state = gen.traffic_state("RD-B-01")
        if state == TrafficPathState.RECOVERING:
            recovering_lane.append(vals["lane_availability"])
            recovering_speed.append(vals["avg_speed_kmh"])
        elif recovering_lane and state == TrafficPathState.CLEAR:
            break
    assert len(recovering_lane) >= 2
    assert recovering_lane[0] < baselines["lane_availability"]
    assert recovering_lane[-1] > recovering_lane[0]
    assert recovering_speed[-1] >= recovering_speed[0]


def test_surface_changes_slowly() -> None:
    gen = RoadTelemetryGenerator(seed=15)
    baselines = _segment_baselines(zone="zone-c")
    surfaces: list[float] = []
    for i in range(1, 12):
        vals = gen.tick_metrics(
            asset_id="RD-C-01",
            asset_type="road_segment",
            zone_id="zone-c",
            behavior=ZoneRoadBehavior.DEGRADING,
            intensity=min(1.0, 0.08 * i),
            baselines=baselines,
        )
        surfaces.append(vals["surface_condition_index"])
    # Slow pavement walk — no multi-point jumps per tick.
    deltas = [abs(surfaces[i] - surfaces[i - 1]) for i in range(1, len(surfaces))]
    assert max(deltas) < 1.0
    assert surfaces[-1] <= surfaces[0] + 0.5


def test_congestion_couples_to_speed_and_lanes() -> None:
    gen = RoadTelemetryGenerator(seed=8)
    baselines = _segment_baselines(zone="zone-d")
    # Force incident so lanes drop and speed falls — congestion should rise.
    congestions: list[float] = []
    for _ in range(30):
        gen.set_zone_intensity("zone-d", 0.9)
        vals = gen.tick_metrics(
            asset_id="RD-D-01",
            asset_type="road_segment",
            zone_id="zone-d",
            behavior=ZoneRoadBehavior.STRONG_DEGRADING,
            intensity=0.9,
            baselines=baselines,
        )
        if gen.traffic_state("RD-D-01") == TrafficPathState.INCIDENT:
            congestions.append(vals["congestion_index"])
            assert vals["lane_availability"] == INCIDENT_LANE_AVAILABILITY
            assert vals["avg_speed_kmh"] < baselines["avg_speed_kmh"]
        elif congestions:
            break
    assert congestions
    assert congestions[-1] > baselines["congestion_index"]


# ---------------------------------------------------------------------------
# E. Persistence / batch evaluation
# ---------------------------------------------------------------------------


def test_persist_tick_uses_evaluate_road_false_and_batch_evaluate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.NORMAL)
        evaluate_calls: list[str] = []
        persist_kwargs: list[dict] = []

        from app.services.road_service import RoadService
        from app.services.telemetry_service import TelemetryService

        original_persist = TelemetryService.persist_envelope
        original_evaluate = RoadService.evaluate_condition

        def tracking_persist(self, **kwargs):  # type: ignore[no-untyped-def]
            persist_kwargs.append(kwargs)
            return original_persist(self, **kwargs)

        def tracking_evaluate(self, asset_id: str):  # type: ignore[no-untyped-def]
            evaluate_calls.append(asset_id)
            return original_evaluate(self, asset_id)

        with (
            patch.object(TelemetryService, "persist_envelope", tracking_persist),
            patch.object(RoadService, "evaluate_condition", tracking_evaluate),
        ):
            count = sim.persist_tick()

        assert count == 24
        assert len(persist_kwargs) == 24
        for kwargs in persist_kwargs:
            assert kwargs.get("commit") is False
            assert kwargs.get("evaluate_road") is False
            assert kwargs.get("utility_kind") == "road"

        # One evaluate per touched asset (8 Road assets).
        assert sorted(evaluate_calls) == sorted(ROAD_ASSET_IDS)
        assert len(evaluate_calls) == 8
    finally:
        db.close()


def test_traffic_volume_persists_without_solo_health_findings() -> None:
    """Volume is persisted by the simulator; volume-only history stays unavailable."""
    seed_all()
    db = SessionLocal()
    try:
        from datetime import datetime, timezone

        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.services.telemetry_service import TelemetryService
        from app.utilities.road.health import HEALTH_ASSESSMENT_METRIC_KEYS

        # Simulator tick persists volume among the five segment metrics.
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.NORMAL)
        sim.persist_tick()
        volume_row = (
            db.query(Telemetry)
            .filter(
                Telemetry.sensor_id == "SNS-RD-A-01-traffic_volume_vph",
                Telemetry.metric_key == "traffic_volume_vph",
            )
            .order_by(Telemetry.recorded_at.desc(), Telemetry.id.desc())
            .first()
        )
        assert volume_row is not None
        assert math.isfinite(float(volume_row.value))

        # Isolate volume-only evaluation: drop prior health-assessment history so
        # RoadService cannot backfill usable metrics from earlier simulator ticks.
        for metric_key in HEALTH_ASSESSMENT_METRIC_KEYS:
            db.query(Telemetry).filter(
                Telemetry.sensor_id == f"SNS-RD-A-01-{metric_key}",
                Telemetry.metric_key == metric_key,
            ).delete(synchronize_session=False)

        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        profile = dict(asset.profile or {})
        for key in (
            "avg_speed_kmh",
            "congestion_index",
            "surface_condition_index",
            "lane_availability",
            "condition",
            "condition_alert_codes",
            "condition_drivers",
        ):
            profile.pop(key, None)
        asset.profile = profile
        db.commit()

        TelemetryService(db).persist_envelope(
            asset_id="RD-A-01",
            metric_key="traffic_volume_vph",
            envelope=TelemetryEnvelope(
                value=1200.0,
                unit="vehicles/hour",
                quality="good",
                metric_key="traffic_volume_vph",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="road",
            commit=True,
            evaluate_road=True,
        )
        db.refresh(asset)
        assert (asset.profile or {}).get("condition") == "unavailable"
        assert (asset.profile or {}).get("condition_alert_codes") in (None, [])
    finally:
        db.close()


def test_commit_once_per_tick() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=1, mode=RoadScenarioMode.NORMAL)
        commit = MagicMock(wraps=db.commit)
        with patch.object(db, "commit", commit):
            sim.persist_tick()
        assert commit.call_count == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# F. CLI / graceful conventions
# ---------------------------------------------------------------------------


def test_cli_mode_choices_and_once_entrypoint() -> None:
    from app.simulator.road.scenarios import RoadScenarioMode

    assert {m.value for m in RoadScenarioMode} == {"normal", "degrading", "mixed"}

    seed_all()
    db = SessionLocal()
    try:
        # Equivalent of --once --mode mixed without process spawn.
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.MIXED)
        count = sim.persist_tick()
        assert count == 24
    finally:
        db.close()


def test_ticks_handling_preserves_fsm_state() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RoadAssetSimulator(db, seed=42, mode=RoadScenarioMode.DEGRADING)
        for _ in range(5):
            sim.persist_tick()
        # Intensity should accumulate across ticks on the same instance.
        assert sim.generator.zone_intensity("zone-c") > 0.28
    finally:
        db.close()


def test_water_power_gas_communications_simulator_modules_untouched_importable() -> None:
    """Smoke: sibling simulators still import; this file does not alter them."""
    from app.simulator.communications.asset_simulator import CommunicationsAssetSimulator
    from app.simulator.gas.asset_simulator import GasAssetSimulator
    from app.simulator.power.asset_simulator import PowerAssetSimulator
    from app.simulator.water.asset_simulator import WaterAssetSimulator

    assert CommunicationsAssetSimulator is not None
    assert GasAssetSimulator is not None
    assert PowerAssetSimulator is not None
    assert WaterAssetSimulator is not None
