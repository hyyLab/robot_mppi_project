import numpy as np
import pytest

from algorithms.dwa import DWA, dynamic_window
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation


def planner(**kwargs):
    return DWA(RobotParams(), 0.1, np.random.default_rng(1), **kwargs)


def test_grid_covers_intersection_of_actuator_and_speed_limits():
    params = RobotParams(0.8, 1.3, 1.2, 1.5)
    grid = dynamic_window(RobotState(v=-0.75, w=1.25), params, 0.1, 5, 7)
    assert grid.shape == (35, 2)
    np.testing.assert_allclose(grid.min(axis=0), [-0.8, 1.1])
    np.testing.assert_allclose(grid.max(axis=0), [-0.63, 1.3])
    assert len(np.unique(grid, axis=0)) == 35


def test_clear_road_accelerates_and_tracks_goal_bearing():
    plan = planner(horizon=16, v_samples=5, w_samples=11)
    (v, w), debug = plan.plan(Observation(RobotState(), (), (5, 0)))
    assert (v, w) == pytest.approx((0.1, 0))
    assert debug.num_samples == 55
    assert np.isinf(debug.predicted_min_clearance)
    for side in (-1, 1):
        (_, w), _ = plan.plan(Observation(RobotState(), (), (0, side * 5)))
        assert w * side > 0


def test_stationary_obstacle_blocks_straight_motion():
    obstacle = ObstacleState(1.55, 0.42, 0.25, 0, 0)
    obs = Observation(RobotState(v=0.8), (obstacle,), (5, 0))
    (v, w), debug = planner(horizon=24).plan(obs)
    assert 0.7 <= v <= 0.9
    assert w < 0
    assert debug.predicted_min_clearance >= 0
    assert debug.predicted_collision_probability is None


def test_moving_obstacle_approaching_lane_changes_action():
    state = RobotState(v=0.8)
    commands = []
    for vy in (0, -0.65):
        obj = ObstacleState(1.6, 1.7, 0.25, 0, vy)
        u, debug = planner(horizon=22).plan(Observation(state, (obj,), (6, 0)))
        commands.append(u)
        assert debug.predicted_min_clearance >= 0
    assert commands[0] == pytest.approx((0.9, 0))
    assert commands[0] != commands[1]


def test_entire_window_in_collision_requests_feasible_braking():
    obstacle = ObstacleState(0.51, 0, 0.25, 0, 0)
    obs = Observation(RobotState(v=1, w=0.5), (obstacle,), (5, 0))
    u, debug = planner().plan(obs)
    assert u == pytest.approx((0.9, 0.3))
    assert debug.predicted_min_clearance < 0


@pytest.mark.parametrize("kwargs", [{"horizon": 0}, {"v_samples": 1}, {"w_samples": 1.5}])
def test_invalid_grid(kwargs):
    with pytest.raises(ValueError):
        planner(**kwargs)
