import numpy as np
import pytest

from algorithms.base import rollout
from algorithms.mppi import MPPI, softmax_weights, trajectory_cost
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState, step_robot
from environment.simulator import Observation


def planner(seed=7, **kwargs):
    return MPPI(RobotParams(), 0.1, np.random.default_rng(seed), **kwargs)


def test_stable_softmax_handles_offsets_and_temperature():
    costs = np.array([1e6, 1e6, 1e6 + 2, 2e6])
    expected = np.array([1, 1, np.exp(-1), 0])
    np.testing.assert_allclose(softmax_weights(costs, 2), expected / expected.sum())
    assert softmax_weights(costs, 0.2)[0] > softmax_weights(costs, 2)[0]
    assert softmax_weights(costs, 0.2).sum() == pytest.approx(1)


def test_goal_clearance_collision_and_smoothness_costs():
    state = RobotState()
    requests = np.zeros((3, 4, 2))
    requests[0, :, 0] = 0.5
    requests[2, :, 1] = [0.1, -0.1, 0.1, -0.1]
    paths = rollout(state, requests, 0.1, RobotParams())
    gaps = np.full((3, 4), np.inf)
    obs = Observation(state, (), (5, 0))
    free = trajectory_cost(obs, paths, gaps)
    assert free[0] < free[1] < free[2]
    gaps[0, 2] = 0
    grazing = trajectory_cost(obs, paths, gaps)
    gaps[0, 2] = -1e-6
    collision = trajectory_cost(obs, paths, gaps)
    assert free[0] < grazing[0] < collision[0]
    assert collision[0] > collision[1]


def test_gaussian_proposals_weighted_update_first_action_and_shift():
    p = planner(horizon=6, num_samples=9, noise_block=1, noise_sigma=(0.5, 0.7))
    obs = Observation(RobotState(v=0.63, w=-0.35), (), (5, 1))
    assert p.mean.shape == (6, 2)
    expected_samples = p.mean + np.random.default_rng(7).normal(
        scale=(0.5, 0.7), size=(9, 6, 2)
    )
    candidates = rollout(obs.robot, expected_samples, p.dt, p.params)
    cost = trajectory_cost(obs, candidates, np.full((9, 6), np.inf))
    weights = softmax_weights(cost, p.temperature)
    updated = np.einsum("i,ijk->jk", weights, candidates.controls)
    control, debug = p.plan(obs)
    assert control == pytest.approx(updated[0])
    np.testing.assert_allclose(p.mean[:-1], updated[1:])
    assert p.mean[-1] == pytest.approx(updated[-1])
    assert debug.num_samples == 9
    assert debug.predicted_collision_probability is None
    executed = step_robot(obs.robot, control, p.dt, p.params)
    assert (executed.v, executed.w) == pytest.approx(control)


def test_seed_replays_consecutive_updates_and_respects_constraints():
    p, q = planner(), planner()
    state = RobotState(w=1.48, v=-0.96)
    for _ in range(5):
        obs = Observation(state, (ObstacleState(1.3, 0, 0.3, 0, 0),), (4, 0))
        u, debug = p.plan(obs)
        assert (u, debug) == q.plan(obs)
        state = step_robot(state, u, p.dt, p.params)
        assert (state.v, state.w) == pytest.approx(u)
        assert np.isfinite(debug.predicted_min_clearance)


def test_open_loop_goal_progress_under_replanning():
    p = planner()
    state = RobotState()
    for _ in range(60):
        u, _ = p.plan(Observation(state, (), (2.0, 0.0)))
        state = step_robot(state, u, p.dt, p.params)
        if np.hypot(state.x - 2, state.y) <= 0.25:
            return
    pytest.fail("failed to enter the goal disc")


@pytest.mark.parametrize("kw", [
    {"temperature": 0}, {"temperature": np.nan}, {"horizon": 0}, {"num_samples": 0},
    {"noise_sigma": (0.1,)}, {"noise_sigma": (0, 1)}, {"noise_sigma": (np.inf, 1)},
    {"noise_block": -1},
])
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        planner(**kw)
