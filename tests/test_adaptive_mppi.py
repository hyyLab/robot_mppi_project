import numpy as np
import pytest

from algorithms.adaptive_mppi import AdaptiveMPPI, barrier_cost
from algorithms.base import rollout
from algorithms.mppi import MPPI, trajectory_cost
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation


def make(cls=AdaptiveMPPI, **kwargs):
    return cls(RobotParams(), 0.1, np.random.default_rng(11), horizon=10, **kwargs)


def observe(x=None, vx=0.0):
    obstacles = () if x is None else (ObstacleState(x, 0, 0.25, vx, 0),)
    return Observation(RobotState(), obstacles, (5.0, 0.0))


def test_signed_gap_and_bounded_variance_follow_forecast_not_only_current_frame():
    p = make()
    original = p.noise_sigma.copy()
    scales = []
    for obs in [observe(), observe(1.5), observe(1.5, -0.5), observe(1.5, -1), observe()]:
        p.mean[:] = (0.8, 0)
        p.plan(obs)
        scales.append(p.last_variance_scale)
        if not obs.obstacles:
            assert np.isposinf(p.last_nominal_gap)
        else:
            assert p.last_nominal_gap == pytest.approx(abs(1.5 + obs.obstacles[0].vx - 0.52) - 0.5)
        np.testing.assert_allclose(p.sampling_variance, scales[-1] * original ** 2)
    assert scales == pytest.approx([0.5, 1.1, 2.0, 2.0, 0.5])
    np.testing.assert_array_equal(p.noise_sigma, original)


def test_actual_noise_scales_by_sqrt_and_retains_block_correlation():
    p = make(num_samples=4096, noise_block=3)
    p.plan(observe(0.6))
    noise = p._sample() - p.mean
    np.testing.assert_allclose(noise[:, 0], noise[:, 2], atol=1e-15)
    np.testing.assert_allclose(noise[:, ::3].var(axis=(0, 1)), 2 * p.noise_sigma ** 2, rtol=0.04)


def test_barrier_charges_duration_and_is_finite_inside_obstacles():
    gaps = np.array([[np.inf, 0.5], [0.0, 0.5], [0.0, 0.0], [-0.5, 0.0]])
    expected = np.array([0.0, 0.5, 1.0, 2.5])
    np.testing.assert_allclose(barrier_cost(gaps, 0.5), expected)
    p = make(barrier_margin=0.5, barrier_weight=2.0)
    obs = observe()
    paths = rollout(obs.robot, np.zeros((4, 2, 2)), p.dt, p.params)
    costs = p._costs(obs, paths, gaps)
    np.testing.assert_allclose(costs - trajectory_cost(obs, paths, gaps), 2 * expected)


@pytest.mark.parametrize("options", [
    {"adaptive_exploration": False}, {"barrier_weight": 0, "variance_limits": (1, 1)},
])
def test_ablations_match_mppi_exactly(options):
    p, baseline = make(**options), make(MPPI)
    for obs in [observe(0.9), observe(2.0, -1), observe()]:
        assert p.plan(obs) == baseline.plan(obs)
        np.testing.assert_array_equal(p.mean, baseline.mean)
        np.testing.assert_array_equal(p.sampling_variance, baseline.noise_sigma ** 2)


@pytest.mark.parametrize("options", [
    {"variance_limits": (0, 2)}, {"variance_limits": (0.2, np.inf)},
    {"variance_limits": (1.1, 2)}, {"barrier_margin": 0},
    {"barrier_weight": -1}, {"exploration_distance": np.nan}, {"adaptive_exploration": "false"},
])
def test_invalid_parameters(options):
    with pytest.raises(ValueError):
        make(**options)
