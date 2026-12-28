from dataclasses import FrozenInstanceError, asdict
from math import hypot

import numpy as np
import pytest

from environment.obstacles import Obstacle, ObstacleState, generate_trajectory


def trace(obstacle, dt=0.1, steps=100, seed=7):
    return generate_trajectory(obstacle, dt, steps, np.random.default_rng(seed))


def test_static_and_constant_velocity_include_initial_state():
    fixed = Obstacle(1, 2, 0.3)
    assert trace(fixed, steps=2) == (ObstacleState(1, 2, 0.3, 0, 0),) * 3
    line = Obstacle(1, 2, 0.3, -2, 1, "linear")
    assert trace(line, dt=0.5, steps=2) == (
        ObstacleState(1, 2, 0.3, -2, 1),
        ObstacleState(0, 2.5, 0.3, -2, 1),
        ObstacleState(-1, 3, 0.3, -2, 1),
    )


def test_periodic_quarter_turn_and_full_return():
    circle = Obstacle(1, 2, 0.3, 1, 0, "periodic", period=4)
    states = trace(circle, steps=40)
    quarter, end = states[10], states[40]
    r = 2 / np.pi
    assert (quarter.x, quarter.y, quarter.vx, quarter.vy) == pytest.approx((1+r, 2+r, 0, 1))
    assert (end.x, end.y, end.vx, end.vy) == pytest.approx((1, 2, 1, 0))


@pytest.mark.parametrize("motion", ["random_turn", "random_accel"])
def test_seed_replay_and_common_prefix(motion):
    obj = Obstacle(0, 0, 0.2, 0.6, 0.8, motion)
    states = trace(obj)
    assert states == trace(obj)
    assert states[:11] == trace(obj, steps=10)
    assert states != trace(obj, seed=8)
    for prev, cur in zip(states, states[1:]):
        assert (cur.x-prev.x, cur.y-prev.y) == pytest.approx((0.1*prev.vx, 0.1*prev.vy))
    speeds = [hypot(s.vx, s.vy) for s in states]
    if motion == "random_turn":
        assert speeds == pytest.approx(np.ones(len(states)))
        assert any(s.vx != 0.6 for s in states)
    else:
        assert min(speeds) > 0
        assert np.any(np.diff(speeds) > 0) and np.any(np.diff(speeds) < 0)
        for s in states:
            assert 0.8 * s.vx == pytest.approx(0.6 * s.vy)


def test_future_turn_is_hidden_and_splits_the_step_at_its_exact_time():
    line = trace(Obstacle(0, 0, 0.2, 1, 0, "linear"), dt=1, steps=3)
    turn = trace(Obstacle(0, 0, 0.2, 1, 0, "sudden_turn", turn_time=1.5), dt=1, steps=3)
    assert line[:2] == turn[:2]
    assert asdict(turn[1]) == {"x": 1, "y": 0, "radius": 0.2, "vx": 1, "vy": 0}
    assert not hasattr(turn[1], "motion")
    with pytest.raises(FrozenInstanceError):
        turn[1].x = 99
    assert (turn[2].x, abs(turn[2].y), turn[2].vx, abs(turn[2].vy)) == (1.5, 0.5, 0, 1)
    assert turn[3].y == 3 * turn[2].y


@pytest.mark.parametrize("kwargs", [
    {"x": np.nan}, {"radius": 0}, {"radius": -1}, {"vx": np.inf},
    {"vx": 1}, {"motion": "unknown"}, {"period": 0}, {"turn_time": -1},
])
def test_invalid_obstacle(kwargs):
    with pytest.raises(ValueError):
        Obstacle(**({"x": 0, "y": 0, "radius": 0.3} | kwargs))


@pytest.mark.parametrize("dt,steps", [(0, 1), (-1, 1), (np.nan, 1), (1, -1), (1, 1.5)])
def test_invalid_clock(dt, steps):
    with pytest.raises(ValueError):
        trace(Obstacle(0, 0, 0.3), dt=dt, steps=steps)


def test_hidden_future_does_not_change_observations_before_turn():
    line = trace(Obstacle(0, 0, 0.2, 0.6, -0.2, "linear"), steps=29)
    turn = trace(Obstacle(0, 0, 0.2, 0.6, -0.2, "sudden_turn"), steps=30)
    assert line == turn[:-1]
    assert (abs(turn[-1].vx), abs(turn[-1].vy)) == (0.2, 0.6)


def test_random_accel_stays_on_axis():
    states = trace(Obstacle(0, 0, 0.2, 0, -0.3, "random_accel"))
    assert all(s.x == s.vx == 0 and s.vy < 0 for s in states)
