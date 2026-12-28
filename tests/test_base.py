import numpy as np
import pytest

from algorithms.base import PlanDebug, Planner, clearance, rollout
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState, step_robot
from environment.simulator import Observation


class Coast(Planner):
    def plan(self, obs):
        return (obs.robot.v, obs.robot.w), PlanDebug(1, float("inf"))


def test_planner_takes_a_frame_and_returns_action_and_diagnostics():
    rng = np.random.default_rng(42)
    planner = Coast(RobotParams(), 0.1, rng)
    obs = Observation(RobotState(v=0.4), (), (1, 1))
    u, debug = planner.plan(obs)
    assert planner.rng is rng
    assert u == (0.4, 0.0)
    assert debug.num_samples == 1
    assert debug.predicted_collision_probability is None
    assert debug.risk_evaluations == 0


@pytest.mark.parametrize("dt", [0, -1, np.inf, np.nan, True])
def test_invalid_step(dt):
    with pytest.raises(ValueError):
        Coast(RobotParams(), dt, np.random.default_rng(0))


def test_batch_rollouts_match_every_simulator_step():
    rng = np.random.default_rng(12)
    params = RobotParams(0.72, 1.15, 1.8, 3, 0.33)
    initial = RobotState(9, 2, -3.13, -0.6, -1.1)
    requests = rng.normal(size=(8, 40, 2)) * 2
    original = requests.copy()
    paths = rollout(initial, requests, 0.12, params)
    np.testing.assert_array_equal(requests, original)
    for i, sequence in enumerate(requests):
        robot = initial
        for k, u in enumerate(sequence):
            robot = step_robot(robot, u, 0.12, params)
            assert paths.xy[i, k] == pytest.approx((robot.x, robot.y))
            assert paths.heading[i, k] == pytest.approx(robot.theta)
            assert paths.controls[i, k] == pytest.approx((robot.v, robot.w))


def test_synchronized_forecast_contact_and_empty_map():
    params = RobotParams()
    xy = np.zeros((2, 3, 2))
    xy[1, :, 0] = 4
    moving = ObstacleState(0, 1, 0.25, 0, -1)
    fixed = ObstacleState(4, 0.75, 0.25, 0, 0)
    gap = clearance(xy, (moving, fixed), 0.5, params.radius)
    np.testing.assert_allclose(gap, [[0, -0.5, 0], [0.25, 0.25, 0.25]])
    assert np.isposinf(clearance(xy, (), 0.5, params.radius)).all()
