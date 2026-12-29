"""Phase eight timing, action selection and execution tests."""

from itertools import count

import numpy as np
import pytest

from algorithms.base import PlanDebug
from environment.robot import RobotParams
from experiments import benchmark as bench


def short_config(steps=2):
    cfg = bench.load_config()
    cfg["simulation"]["max_steps"] = steps
    return cfg


def test_strict_deadline_and_actual_velocity(monkeypatch):
    # The first command is clipped by the simulator. The fourth call must
    # brake from the third executed state, including reverse motion.
    class Planner:
        params = RobotParams()
        dt = 0.05

        def plan(self, obs):
            return (-1.0, 1.5), PlanDebug(1, 1.0)

    times = iter([0, 8_000_000, 10_000_000, 11_000_000, 20_000_000, 28_000_001,
                  30_000_000, 39_000_000])
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(times))
    monkeypatch.setattr(bench, "build_planner", lambda *args: Planner())
    row = bench.run_episode("A", 0, "MPPI", short_config(4), deadline_ms=8)
    assert row["steps"] == 4 and row["outcome"] == "timeout"
    assert row["deadline_misses"] == row["brake_actions"] == row["plan_actions"] == 2
    assert row["miss_rate"] == 0.5
    assert row["planning_time_max_ms"] == 9
    actions = row["actions"]
    assert [a["source"] for a in actions] == ["plan", "plan", "brake", "brake"]
    assert [a["planned_v"] for a in actions] == [-1] * 4
    assert [a["executed_v"] for a in actions] == pytest.approx([-0.05, -0.1, -0.05, 0])
    assert [a["executed_w"] for a in actions] == pytest.approx([0.1, 0.2, 0.1, 0])


@pytest.mark.parametrize("algorithm", bench.ALGORITHM_NAMES)
def test_all_planners_late_and_on_time(monkeypatch, algorithm):
    times = count(0, 12_000_000)
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(times))
    args = ("F", 1, algorithm, short_config())
    native = bench.run_episode(*args)
    late = bench.run_episode(*args, deadline_ms=8)
    timely = bench.run_episode(*args, deadline_ms=16)
    assert "actions" not in native and "deadline_misses" not in native
    assert late["brake_actions"] == 2 and late["path_length_m"] == 0
    assert timely["brake_actions"] == 0 and timely["plan_actions"] == 2
    assert native["path_length_m"] == timely["path_length_m"]
    assert native["min_clearance_m"] == timely["min_clearance_m"]


@pytest.mark.parametrize("budget", [0, -1, np.nan, np.inf])
def test_invalid_deadlines(budget):
    with pytest.raises(ValueError, match="deadline_ms"):
        bench.run_episode("A", 0, "MPPI", short_config(), deadline_ms=budget)


def test_reproducible_independent_permutations():
    from experiments.deadline import algorithm_order

    orders = [algorithm_order(s, seed) for s in bench.SCENARIO_NAMES for seed in range(30)]
    assert all(sorted(order) == sorted(bench.ALGORITHM_NAMES) for order in orders)
    assert algorithm_order("open", 0) == orders[0]
    assert len(set(orders)) > 150 and orders[0] != orders[30]


def test_resume_exact_order_and_actions(tmp_path, monkeypatch):
    import pandas as pd
    from experiments import deadline

    cfg = short_config()
    calls = []

    def interrupt(*args, **kwargs):
        if len(calls) == 3:
            raise InterruptedError
        calls.append(args[2])
        return bench.run_episode(*args, **kwargs)

    monkeypatch.setattr(deadline, "run_episode", interrupt)
    args = dict(cfg=cfg, scenarios=["A"], seeds=[5], out=tmp_path)
    with pytest.raises(InterruptedError):
        deadline.run_deadline(**args)
    trace = tmp_path / "actions_A.csv.gz"
    prefix = trace.read_bytes()
    with trace.open("ab") as stream:
        stream.write(b"cancelled partial write")
    monkeypatch.setattr(deadline, "run_episode", bench.run_episode)
    deadline.run_deadline(**args)
    assert trace.read_bytes().startswith(prefix)
    table = tmp_path / "episodes_A.csv"
    episodes = pd.read_csv(table)
    actions = pd.read_csv(trace)
    order = deadline.algorithm_order("A", 5)
    assert calls == list(order[:3]) and list(episodes.algorithm) == list(order)
    assert episodes.run_order.eq("|".join(order)).all()
    assert episodes.order_position.tolist() == list(range(1, 8))
    assert list(actions.algorithm) == list(episodes.algorithm.repeat(2))
    assert actions.source.eq("brake").equals(actions.planning_ms.gt(8))
    assert episodes.brake_actions.sum() == (actions.source == "brake").sum()
    saved = table.read_bytes(), trace.read_bytes()
    deadline.run_deadline(**args)
    deadline.run_deadline(cfg, scenarios=["B"], seeds=[5], out=tmp_path)
    assert (tmp_path / "episodes_B.csv").exists()
    assert saved == (table.read_bytes(), trace.read_bytes())
    with pytest.raises(ValueError, match="configuration differs"):
        deadline.run_deadline(**args, deadline_ms=16)
    trace.write_bytes(prefix)
    with pytest.raises(ValueError, match="missing committed actions"):
        deadline.run_deadline(**args)


def test_reject_unrelated_output_and_bad_schedule(tmp_path):
    from experiments import deadline

    (tmp_path / "old.csv").write_text("untouched")
    with pytest.raises(ValueError, match="empty directory"):
        deadline.run_deadline(short_config(), out=tmp_path)
    with pytest.raises(ValueError, match="nonnegative"):
        deadline.run_deadline(short_config(), seeds=[-1], out=tmp_path)
    with pytest.raises(ValueError, match="inconsistent"):
        deadline._resume("A", [dict(seed=0, scenario="B")], tmp_path, 8)
