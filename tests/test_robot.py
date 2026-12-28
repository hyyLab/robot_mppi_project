import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from environment.robot import RobotParams, RobotState, step_robot


def test_straight_motion_uses_heading_and_leaves_input_unchanged():
    start = RobotState(2, 3, math.pi / 2, v=0.6)
    end = step_robot(start, [0.6, 0], 0.5)
    assert (end.x, end.y, end.theta) == pytest.approx((2, 3.3, math.pi / 2))
    assert start.y == 3
    with pytest.raises(FrozenInstanceError):
        start.v = 1


def test_turn_in_place():
    state = RobotState(2, -1, math.pi)
    end = step_robot(state, np.array([0, 1]), 0.5)
    assert (end.x, end.y, end.theta, end.v, end.w) == (2, -1, math.pi + 0.5, 0, 1)


def test_arc_uses_previous_heading_and_follows_unit_circle():
    state = RobotState(v=1, w=1)
    dt = math.pi / 200
    first = step_robot(state, (1, 1), dt)
    assert (first.x, first.y, first.theta) == (dt, 0, dt)
    for _ in range(100):
        state = step_robot(state, (1, 1), dt)
    # Explicit Euler accumulates a first-order error over a quarter circle.
    assert (state.x, state.y) == pytest.approx((1, 1), abs=dt)
    assert state.theta == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("sign", [-1, 1])
def test_acceleration_limits_apply_before_motion_and_on_reversal(sign):
    params = RobotParams(max_acc_v=0.5, max_acc_w=1.5)
    first = step_robot(RobotState(), (sign, sign), 0.2, params)
    assert (first.v, first.w) == pytest.approx((sign * 0.1, sign * 0.3))
    assert (first.x, first.y, first.theta) == pytest.approx((sign * 0.02, 0, sign * 0.06))
    second = step_robot(first, (-sign, -sign), 0.2, params)
    assert (second.v, second.w) == pytest.approx((0, 0))


@pytest.mark.parametrize("sign", [-1, 1])
def test_speed_limits_and_exact_boundary(sign):
    params = RobotParams(max_v=0.75, max_w=1.25)
    boundary = (sign * params.max_v, sign * params.max_w)
    end = step_robot(RobotState(), (sign * 9, sign * 8), 1, params)
    assert (end.v, end.w) == boundary
    assert step_robot(RobotState(), boundary, 1, params) == end


@pytest.mark.parametrize("field", ["max_v", "max_w", "max_acc_v", "max_acc_w", "radius"])
@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
def test_invalid_parameters(field, value):
    with pytest.raises(ValueError):
        RobotParams(**{field: value})


@pytest.mark.parametrize("field", ["x", "y", "theta", "v", "w"])
def test_invalid_state(field):
    with pytest.raises(ValueError):
        RobotState(**{field: math.nan})


@pytest.mark.parametrize("state", [RobotState(v=-1.01), RobotState(w=1.51)])
def test_initial_speed_outside_limits(state):
    with pytest.raises(ValueError):
        step_robot(state, (0, 0), 0.1)


@pytest.mark.parametrize("dt", [0, -1, True, math.nan, math.inf])
def test_invalid_time_step(dt):
    with pytest.raises(ValueError):
        step_robot(RobotState(), (1, 1), dt)


@pytest.mark.parametrize("u", [
    None, 1, (), (1,), (1, 2, 3), np.ones((2, 1)),
    (math.nan, 0), (0, math.inf), (True, 0), ("1", 0),
])
def test_invalid_control(u):
    with pytest.raises(ValueError):
        step_robot(RobotState(), u, 0.1)
