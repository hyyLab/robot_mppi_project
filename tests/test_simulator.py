"""Episode semantics, observation isolation and paired replay."""

from dataclasses import FrozenInstanceError, asdict
from math import inf, nan, nextafter
from pathlib import Path

import numpy as np
import pytest
import yaml

from environment.obstacles import Obstacle, ObstacleState
from environment.robot import RobotParams, RobotState
from environment.scenarios import Scenario, make_scenario
from environment.simulator import Observation, Simulator


RUNNING = {"collision": False, "reached": False, "timeout": False}
EMPTY = Scenario(RobotState(), (10, 0), ())


def test_defaults_match_experiment_config():
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    sim = Simulator()
    assert cfg["robot"] == asdict(sim.robot_params)
    assert cfg["simulation"] == {
        "dt": sim.dt, "max_steps": sim.max_steps, "goal_tolerance": sim.goal_tolerance
    }


def test_observation_is_a_current_snapshot_and_logs_applied_motion():
    obstacle = Obstacle(3, 2, 0.3, 0, -1, "sudden_turn", turn_time=1.5)
    sim = Simulator(Scenario(RobotState(), (6, 1), (obstacle,)), dt=0.5)
    first, done, info = sim.reset(7)
    assert not done and info == RUNNING
    assert asdict(first) == {
        "robot": asdict(RobotState()),
        "obstacles": ({"x": 3, "y": 2, "vx": 0, "vy": -1, "radius": 0.3},),
        "goal": (6, 1),
    }
    with pytest.raises(FrozenInstanceError):
        first.goal = (0, 1)
    before = sim.trajectory
    second, done, info = sim.step(np.array([5, -4]))
    assert not done and info == RUNNING
    assert second == Observation(
        RobotState(0.25, 0, -0.5, 0.5, -1), (ObstacleState(3, 1.5, 0.3, 0, -1),), (6, 1)
    )
    assert before == (first,)
    assert sim.trajectory == (first, second)


@pytest.mark.parametrize("x, hits", [
    (nextafter(0.5, 0), True), (0.5, False), (nextafter(0.5, inf), False),
])
def test_strict_radius_sum_at_reset(x, hits):
    scene = Scenario(RobotState(), (5, 0), (Obstacle(3, 1, 0.2), Obstacle(x, 0, 0.125)))
    sim = Simulator(scene, robot_params=RobotParams(radius=0.375))
    first, done, info = sim.reset(1)
    assert done is hits
    assert info == dict(RUNNING, collision=hits)
    assert sim.trajectory == (first,)


def test_static_collision_uses_euclidean_distance_after_motion():
    # At x=0.5 the centers differ by (0.375, 0.375), outside a 0.5 m disc.
    scene = Scenario(RobotState(v=0.5), (5, 0), (Obstacle(0.875, 0.375, 0.25),))
    sim = Simulator(scene, dt=0.5)
    sim.reset(0)
    for _ in range(2):
        assert sim.step((0.5, 0))[1:] == (False, RUNNING)
    obs, done, info = sim.step((0.5, 0))
    assert obs.robot.x == 0.75
    assert done and info == dict(RUNNING, collision=True)


def test_moving_collision_at_goal_on_last_step_takes_precedence():
    obstacle = Obstacle(1.5, 0, 0.25, -0.5, 0, "linear")
    scene = Scenario(RobotState(v=0.5), (0.75, 0), (obstacle,))
    sim = Simulator(scene, dt=0.5, max_steps=3, goal_tolerance=0)
    sim.reset(0)
    sim.step((0.5, 0))
    tangent, done, info = sim.step((0.5, 0))
    assert tangent.obstacles[0].x - tangent.robot.x == 0.5
    assert not done and info == RUNNING
    last, done, info = sim.step((0.5, 0))
    assert last.obstacles[0].x == last.robot.x == last.goal[0]
    assert done and info == dict(RUNNING, collision=True)
    assert len(sim.trajectory) == 4 and sim.trajectory[-1] == last


def test_initial_goal_and_arrival_on_final_step_at_inclusive_tolerance():
    scene = Scenario(RobotState(), (0.75, 0), ())
    sim = Simulator(scene, goal_tolerance=0.75)
    assert sim.reset(0)[1:] == (True, dict(RUNNING, reached=True))
    with pytest.raises(RuntimeError):
        sim.step((1, 0))
    sim = Simulator(scene, dt=0.5, max_steps=1, goal_tolerance=0.5)
    assert sim.reset(0)[1:] == (False, RUNNING)
    assert sim.step((1, 0))[1:] == (True, dict(RUNNING, reached=True))


def test_timeout_reset_and_invalid_actions_do_not_add_frames():
    sim = Simulator(EMPTY, max_steps=2)
    with pytest.raises(RuntimeError, match="reset"):
        sim.step((0, 0))
    first, _, _ = sim.reset(0)
    with pytest.raises(ValueError):
        sim.step((nan, 0))
    assert sim.trajectory == (first,)
    assert sim.step((1, 0))[1:] == (False, RUNNING)
    assert sim.step((1, 0))[1:] == (True, dict(RUNNING, timeout=True))
    with pytest.raises(RuntimeError, match="reset"):
        sim.step((0, 0))
    assert len(sim.trajectory) == 3
    assert sim.reset(0) == (first, False, RUNNING)
    assert sim.trajectory == (first,)
    assert sim.step((0, 0))[1:] == (False, RUNNING)


@pytest.mark.parametrize("name", "ABCDEF")
def test_replay_rebuilds_seeded_map_and_motion(name):
    params = RobotParams(radius=0.35)
    sim = Simulator(name, robot_params=params, max_steps=20)
    scene = make_scenario(name, seed=24, robot_radius=params.radius)

    def run(seed):
        results = [sim.reset(seed)]
        while not results[-1][1]:
            results.append(sim.step((0.4, 0.3)))
        assert sim.trajectory == tuple(result[0] for result in results)
        return results

    original = run(24)
    first = original[0][0]
    assert first.robot == scene.start and first.goal == scene.goal
    assert first.obstacles == tuple(
        ObstacleState(o.x, o.y, o.radius, o.vx, o.vy) for o in scene.obstacles
    )
    assert run(25) != original
    assert run(24) == original


def test_obstacle_truth_is_independent_of_controller_and_run_length():
    scene = make_scenario("D", seed=11)

    def tracks(seed, steps, u):
        sim = Simulator(scene, max_steps=steps)
        sim.reset(seed)
        for _ in range(12):
            sim.step(u)
        return [frame.obstacles for frame in sim.trajectory]

    truth = tracks(4, 12, (0, 0))
    assert truth == tracks(4, 30, (0.7, -0.2))
    other = tracks(5, 12, (0, 0))
    assert truth[0] == other[0] and truth[1:] != other[1:]


@pytest.mark.parametrize("kwargs", [
    {"dt": 0}, {"dt": inf}, {"dt": True}, {"max_steps": 0}, {"max_steps": 1.5},
    {"max_steps": False}, {"goal_tolerance": -0.1}, {"goal_tolerance": nan},
])
def test_invalid_simulation_parameters(kwargs):
    with pytest.raises(ValueError):
        Simulator(**kwargs)


@pytest.mark.parametrize("seed", [-1, False, None, 0.5])
def test_fixed_layout_validates_seed(seed):
    with pytest.raises(ValueError):
        Simulator(EMPTY).reset(seed)


@pytest.mark.parametrize("scene", [
    Scenario(RobotState(v=2), (10, 0), ()), Scenario(RobotState(), (nan, 0), ()),
])
def test_invalid_custom_initial_conditions(scene):
    with pytest.raises(ValueError):
        Simulator(scene).reset(0)
