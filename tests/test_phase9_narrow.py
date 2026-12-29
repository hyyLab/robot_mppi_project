"""Reproducible four-arm schedule and replay of executed, not requested, motion."""

from itertools import product

import pandas as pd
import pytest

from experiments import benchmark
from scripts import phase9_narrow as pilot


def test_switch_matrix_is_complete_and_legacy_list_is_unchanged():
    cfg = benchmark.load_config()
    assert benchmark.ALGORITHM_NAMES == (
        "DWA", "MPPI", "RiskMPPI", "AdaptiveMPPI", "DRPAMPPI", "BARA-budget", "BARA-full",
    )
    switches = set()
    for name, flags in pilot.VARIANTS.items():
        p = benchmark.build_planner(benchmark.canonical_algorithm(name.lower()), 0, cfg)
        actual = p.narrow_guidance, p.narrow_barrier
        assert actual == (flags["narrow_guidance"], flags["narrow_barrier"])
        switches.add(actual)
        assert p.escape_enabled and p.risk_evaluator.checkpoints == (128,)
    assert switches == set(product((False, True), repeat=2))
    assert pilot.SCENES == ("B", "E") and pilot.SEEDS == (0, 1, 2)
    assert set(pilot.block_order("B", 0)) == set(product(pilot.VARIANTS, pilot.MODES))


def test_pilot_preserves_deadline_and_audits_guide_trace(tmp_path, monkeypatch):
    cfg = benchmark.load_config()
    cfg["simulation"]["max_steps"] = 3
    monkeypatch.setattr(pilot, "load_config", lambda: cfg)
    monkeypatch.setattr(pilot, "SCENES", ("B",))
    monkeypatch.setattr(pilot, "SEEDS", (0,))
    ticks = iter([0, 8_000_000, 10_000_000, 18_000_001, 20_000_000, 22_000_000] * 8)
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
    pilot.run(tmp_path)
    pilot.audit(tmp_path)
    times = pilot.paired_times(tmp_path)
    assert len(times) == 3 and times.step.tolist() == [1, 2, 3]
    assert (times[["lite_ms", "narrow_ms"]] > 0).all().all()
    with pytest.raises(FileExistsError):
        pilot.paired_times(tmp_path)
    path = tmp_path / "actions.csv.gz"
    actions = pd.read_csv(path, float_precision="round_trip")
    assert len(actions) == 24
    group = actions[(actions.algorithm == "BARA-Narrow") & (actions["mode"] == "deadline")]
    assert group.source.tolist() == ["plan", "brake", "plan"]
    assert group.guide.eq("entry").all() and group.event.tolist() == ["selected", "held", "held"]
    assert group.executed_v.iloc[1] == 0
    assert group.continuous_gap_m.min() > 0
    assert actions[actions.algorithm == "Lite-Barrier"].guide.eq("none").all()
    with pytest.raises(ValueError, match="empty"):
        pilot.run(tmp_path)
    actions.loc[group.index[0], "guide"] = "exit"
    actions.to_csv(path, index=False)
    with pytest.raises(AssertionError, match="guide"):
        pilot.audit(tmp_path)
