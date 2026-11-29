"""Phase M — corridor master simulator registry + subprocess argv smoke."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.simulator.corridor.registry import (
    CORRIDOR_UTILITY_NAMES,
    CORRIDOR_UTILITY_SIMS,
    ChildRunOptions,
    build_child_argv,
    get_spec,
    parse_utilities_csv,
    resolve_specs,
)


def test_registry_has_nine_live_utilities_no_port() -> None:
    assert len(CORRIDOR_UTILITY_SIMS) == 9
    assert CORRIDOR_UTILITY_NAMES == (
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
        "rail",
    )
    assert "port" not in CORRIDOR_UTILITY_NAMES


def test_flag_mapping_water_omits_mode_rail_supports_no_weather() -> None:
    water = get_spec("water")
    rail = get_spec("rail")
    power = get_spec("power")
    assert water.supports_mode is False
    assert water.supports_no_weather is False
    assert rail.supports_mode is True
    assert rail.supports_no_weather is True
    assert power.supports_mode is True
    assert power.supports_no_weather is False

    options = ChildRunOptions(
        once=True,
        mode="mixed",
        no_weather=True,
        seed=7,
        limit=3,
    )
    water_argv = build_child_argv(water, options, python_executable="python")
    rail_argv = build_child_argv(rail, options, python_executable="python")
    power_argv = build_child_argv(power, options, python_executable="python")

    assert water_argv[:3] == ["python", "-m", "app.simulator.water"]
    assert "--once" in water_argv
    assert "--mode" not in water_argv
    assert "--no-weather" not in water_argv
    assert "--seed" in water_argv and "7" in water_argv

    assert rail_argv[:3] == ["python", "-m", "app.simulator.rail"]
    assert "--mode" in rail_argv and "mixed" in rail_argv
    assert "--no-weather" in rail_argv

    assert "--mode" in power_argv and "mixed" in power_argv
    assert "--no-weather" not in power_argv


def test_continuous_argv_includes_interval_and_ticks() -> None:
    options = ChildRunOptions(once=False, interval=5.0, ticks=10, mode="mixed", seed=42)
    argv = build_child_argv(
        get_spec("airport"),
        options,
        python_executable="python",
    )
    assert "--once" not in argv
    assert argv[argv.index("--interval") + 1] == "5.0"
    assert argv[argv.index("--ticks") + 1] == "10"
    assert argv[argv.index("--mode") + 1] == "mixed"


def test_resolve_utilities_subset_and_csv() -> None:
    specs = resolve_specs(["rail", "water", "rail"])
    assert [s.name for s in specs] == ["rail", "water"]
    assert parse_utilities_csv("water, power, rail") == ("water", "power", "rail")
    assert parse_utilities_csv(None) is None
    assert parse_utilities_csv("") is None
    with pytest.raises(ValueError, match="Unknown"):
        resolve_specs(["port"])


def test_once_with_utilities_rail_invokes_expected_argv() -> None:
    """Mock subprocess — corridor --once --utilities rail builds rail argv."""
    from app.simulator.corridor.orchestrator import run_corridor

    fake_proc = MagicMock()
    fake_proc.stdout = iter(["DIRECT_DB: 36 telemetry points\n"])
    fake_proc.stderr = iter([])
    fake_proc.poll.return_value = 0
    fake_proc.wait.return_value = 0
    fake_proc.pid = 4242

    with patch(
        "app.simulator.corridor.orchestrator.subprocess.Popen",
        return_value=fake_proc,
    ) as popen:
        result = run_corridor(
            ChildRunOptions(once=True, mode="mixed", seed=42, no_weather=True),
            utilities=["rail"],
            python_executable="python",
        )

    assert result.ok
    assert len(result.children) == 1
    assert result.children[0].spec.name == "rail"
    assert result.children[0].exit_code == 0
    popen.assert_called_once()
    argv = popen.call_args.args[0]
    assert argv[:3] == ["python", "-m", "app.simulator.rail"]
    assert "--once" in argv
    assert "--mode" in argv and "mixed" in argv
    assert "--no-weather" in argv
    assert "--seed" in argv and "42" in argv


def test_cli_main_help_mentions_master_and_single(capsys: pytest.CaptureFixture[str]) -> None:
    from app.simulator.corridor.__main__ import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "app.simulator.corridor" in help_text
    assert "app.simulator.rail --once" in help_text
    assert "--utilities" in help_text
    assert "--no-weather" in help_text
