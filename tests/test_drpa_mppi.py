from dataclasses import replace

import numpy as np
import pytest

from algorithms.base import rollout
from algorithms.drpa_mppi import DRPAMPPI
from algorithms.mppi import MPPI, trajectory_cost
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation, Simulator


def blocked(x=0.0, y=0.0, vx=0.0):
    return Observation(RobotState(x, y), (ObstacleState(1.0, 0.0, 0.3, vx, 0),), (5.0, 0.0))


def planner(**kwargs):
    return DRPAMPPI(RobotParams(), 0.05, np.random.default_rng(3), progress_window=3, **kwargs)


def trigger(p):
    p.mean[:] = 0
    for _ in range(3):
        p._update_guidance(blocked())
        assert p.escape_target is None
    p._update_guidance(blocked())
    assert p.escape_target is not None
    np.testing.assert_array_equal(p.local_minimum, [0, 0])


def test_both_trigger_conditions_and_static_blocker_required():
    p = planner()
    for _ in range(6):
        p._update_guidance(blocked())  # stationary robot, but a moving forecast
    assert p.escape_target is None
    for observations in (
        [blocked(x=-0.1 * k) for k in range(6, 0, -1)],  # sustained progress
        [blocked(vx=0.1)] * 6,  # waiting for a moving object
        [blocked(y=1.0)] * 6,  # no obstruction along the goal direction
        [replace(blocked(), obstacles=())] * 6,
    ):
        p = planner()
        p.mean[:] = 0
        for obs in observations:
            p._update_guidance(obs)
        assert p.escape_count == 0


def test_temporary_goal_and_local_repulsion_do_not_mutate_observation():
    p = planner()
    trigger(p)
    obs = blocked()
    paths = rollout(obs.robot, np.zeros((2, 4, 2)), p.dt, p.params)
    gaps = np.full((2, 4), 0.45)
    expected = trajectory_cost(replace(obs, goal=p.escape_target), paths, gaps)
    np.testing.assert_allclose(p._costs(obs, paths, gaps), expected + 1.5 * p.repulsion_weight)
    assert obs.goal == (5, 0)
    p._update_guidance(blocked(x=2))
    assert p.escape_target is p.local_minimum is None
    assert (p.escape_count, p.recovery_count, p.abort_count) == (1, 1, 0)
    np.testing.assert_array_equal(p._costs(obs, paths, gaps), trajectory_cost(obs, paths, gaps))


def test_timeout_is_not_a_recovery_and_requires_new_progress_window():
    p = planner(escape_timeout=2)
    trigger(p)
    for _ in range(3):
        p._update_guidance(blocked())
    assert p.escape_target is p.local_minimum is None
    assert (p.escape_count, p.recovery_count, p.abort_count) == (1, 0, 1)


def test_disabled_exactly_replays_standard_mppi():
    p = planner(escape_enabled=False)
    q = MPPI(RobotParams(), 0.05, np.random.default_rng(3))
    for _ in range(12):
        assert p.plan(blocked()) == q.plan(blocked())
        np.testing.assert_array_equal(p.mean, q.mean)
    assert p.escape_count == 0


def test_local_minima_closed_loop_retreat_and_return_to_goal():
    sim = Simulator("E")
    obs, done, info = sim.reset(0)
    p = DRPAMPPI(sim.robot_params, sim.dt, np.random.default_rng([0, 31]))
    guided_x = []
    while not done:
        command, _ = p.plan(obs)
        if p.escape_target is not None:
            guided_x.append(obs.robot.x)
        obs, done, info = sim.step(command)
    assert info["reached"]
    assert guided_x[0] - min(guided_x) > 3
    assert p.escape_target is None
    assert (p.escape_count, p.recovery_count, p.abort_count) == (1, 1, 0)


@pytest.mark.parametrize("kwargs", [
    {"escape_timeout": 0}, {"trap_radius": 0}, {"guide_margin": -0.1},
    {"min_progress": np.inf}, {"repulsion_weight": np.nan}, {"escape_enabled": "false"},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        planner(**kwargs)
