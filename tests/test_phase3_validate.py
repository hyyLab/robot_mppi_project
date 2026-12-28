import numpy as np
import pytest

from environment.obstacles import Obstacle
from environment.robot import RobotState
from environment.scenarios import Scenario
from environment.simulator import Simulator
from scripts.phase3_validate import build_planner, load_config, run_episode


@pytest.mark.parametrize("algorithm", ["DWA", "MPPI", "RiskMPPI"])
def test_unavoidable_collision_is_scored_from_execution(algorithm):
    cfg = load_config()
    scene = Scenario(RobotState(v=1), (3, 0), (Obstacle(0.51, 0, 0.25),))
    row, frames = run_episode(scene, 0, algorithm, cfg)
    assert row["outcome"] == "collision" and row["collision"]
    assert not row["timeout"] and not row["reached"]
    assert row["steps"] == 1 and len(frames) == 2
    assert row["min_clearance_m"] < 0
    assert row["path_length_m"] == pytest.approx(frames[-1].robot.x)
    assert row["predicted_collision_steps"] == 1
    assert 0 <= row["plan_mean_ms"] <= row["plan_p95_ms"] <= row["plan_max_ms"]
    if algorithm == "RiskMPPI":
        assert row["mean_predicted_probability"] == 1
        assert row["fraction_over_threshold"] == 1
        assert row["risk_evaluations"] == (cfg["mppi"]["num_samples"] + 1) * cfg["risk"]["mc_samples"]
    else:
        assert row["mean_predicted_probability"] is None
        assert row["fraction_over_threshold"] is None
        assert row["risk_evaluations"] == 0


@pytest.mark.parametrize("algorithm", ["DWA", "MPPI", "RiskMPPI"])
def test_already_at_goal_needs_no_planning(algorithm):
    row, frames = run_episode(Scenario(RobotState(), (0.1, 0), ()), 5, algorithm, load_config())
    assert row["reached"] and row["outcome"] == "reached"
    assert row["steps"] == row["path_length_m"] == 0
    assert row["plan_mean_ms"] is None and len(frames) == 1


def test_pairing_timeout_and_repeatability():
    cfg = load_config()
    cfg["simulation"]["max_steps"] = 4
    controls = []
    reference = Simulator("C")
    reference.reset(seed=7)
    for _ in range(4):
        reference.step((0, 0))
    for name in ("DWA", "MPPI", "RiskMPPI"):
        p = build_planner(name, 7, cfg)
        assert p.params == reference.robot_params
        assert p.dt == reference.dt
        assert p.horizon == cfg["mppi"]["horizon"]
        row, frames = run_episode("C", 7, name, cfg)
        assert row["outcome"] == "timeout" and row["timeout"]
        assert row["sim_time_s"] == pytest.approx(0.2)
        assert row["samples_per_update"] == cfg["mppi"]["num_samples"]
        assert [o.obstacles for o in frames] == [o.obstacles for o in reference.trajectory]
        again, replay = run_episode("C", 7, name, cfg)
        assert frames == replay
        assert row["mean_predicted_probability"] == again["mean_predicted_probability"]
        controls.append([o.robot.v for o in frames])
    assert np.isfinite(controls).all()


@pytest.mark.parametrize("scene,seed", [("A", 2), ("C", 1)])
def test_all_planners_can_avoid_an_obstacle_blocking_direct_drive(scene, seed):
    sim = Simulator(scene)
    _, done, info = sim.reset(seed)
    while not done:
        _, done, info = sim.step((1, 0))
    assert info["collision"]
    for name in ("DWA", "MPPI", "RiskMPPI"):
        row, _ = run_episode(scene, seed, name, load_config())
        assert row["reached"], (scene, seed, name, row)
        assert row["min_clearance_m"] >= 0


def test_end_to_end_output_has_all_paired_rows_and_a_chart(tmp_path):
    import csv

    from scripts.phase3_validate import validate

    cfg = load_config()
    cfg["simulation"]["max_steps"] = 2
    validate(cfg, tmp_path)
    with (tmp_path / "phase3_validation.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    assert {(r["scenario"], r["seed"], r["algorithm"]) for r in rows} == {
        (s, k, a) for s in ("A", "C") for k in ("0", "1", "2")
        for a in ("DWA", "MPPI", "RiskMPPI")
    }
    assert all(r["outcome"] == "timeout" and r["timeout"] == "True" for r in rows)
    assert all((r["mean_predicted_probability"] != "") == (r["algorithm"] == "RiskMPPI")
               for r in rows)
    assert (tmp_path / "phase3_validation.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
