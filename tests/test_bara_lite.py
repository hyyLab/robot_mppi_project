"""Fixed-work risk scoring, geometric envelope, and benchmark integration."""

from copy import deepcopy
from math import exp

import numpy as np
import pytest

from algorithms.bara_mppi import BARALite
from algorithms.base import Rollout, clearance, rollout
from algorithms.risk_mppi import risk_penalty
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation
from experiments import benchmark
from risk.adaptive_mc import geometric_bounds
from risk.confidence import clopper_pearson_interval
from risk.shared_mc import shared_sampler


def test_velocity_envelope_uses_largest_time_tail_and_sums_obstacles():
    xy = np.zeros((1, 2, 2))
    # At both times the nominal gap is 2.5 times the position sigma.
    obstacles = (ObstacleState(.5, 0, .25, .25, 0),)
    old = geometric_bounds(xy, obstacles, 1, .25, .1)
    tight = geometric_bounds(xy, obstacles, 1, .25, .1, velocity_envelope=True)
    assert old[1][0] == pytest.approx(2 * exp(-3.125))
    assert tight[1][0] == pytest.approx(exp(-3.125))
    assert tight[1][0] < .05 < old[1][0]
    other = ObstacleState(-.5, 0, .25, -.25, 0)
    two = geometric_bounds(xy, (*obstacles, other), 1, .25, .1, velocity_envelope=True)
    assert two[1][0] == pytest.approx(old[1][0])


def test_velocity_envelope_penetration_and_static_tangency():
    xy = np.zeros((1, 2, 2))
    moving = ObstacleState(.5, 0, .25, -.2, 0)
    lo, hi = geometric_bounds(xy, (moving,), 1, .25, .1, velocity_envelope=True)
    assert lo[0] == pytest.approx(1 - exp(-2)) and hi[0] == 1
    xy[0, :, 0] = .5
    tangent = ObstacleState(0, 0, .25, 0, 0)
    lo, hi = geometric_bounds(xy, (tangent,), 1, .25, .1, velocity_envelope=True)
    assert lo[0] == hi[0] == 0


@pytest.mark.parametrize("sigma", [0., .15])
def test_shared_sampler_matches_unscreened_world_events(sigma):
    xy = np.random.default_rng(99).uniform(-.3, .3, size=(10, 20, 2))
    xy[1] = xy[5]
    obs = (ObstacleState(-4, -3, .25, .1, -.5), ObstacleState(.8, 0, .2, -.2, .1),
           ObstacleState(-.67, .2, .17, .04, -.1), ObstacleState(0, .65, .15, 0, 0))
    ids = np.array([5, 2, 8, 1])
    draw = shared_sampler(xy, obs, .05, .25, sigma, np.random.default_rng(16))
    rng = np.random.default_rng(16)
    for count in (128, 17):
        expected = np.zeros((len(ids), count), bool)
        for obj in obs:
            v = np.tile([obj.vx, obj.vy], (count, 1)).astype(float)
            if sigma and (obj.vx or obj.vy):
                v += rng.normal(0, sigma, v.shape)
            for k in range(20):
                center = (obj.x, obj.y) + (.05 * (k + 1)) * v
                squared = np.sum((xy[ids, k, None] - center) ** 2, axis=2)
                expected |= squared < (.25 + obj.radius) ** 2
        hits = draw(ids, count)
        np.testing.assert_array_equal(hits, expected)
        np.testing.assert_array_equal(hits[0], hits[-1])


def test_lite_scores_upper_not_point_and_rechecks_output():
    p = BARALite(RobotParams(), .05, np.random.default_rng(1), num_samples=8, horizon=20)
    obs = Observation(RobotState(), (ObstacleState(.58, 0, .25, .01, 0),), (4, 0))
    paths = rollout(obs.robot, np.zeros((8, 20, 2)), p.dt, p.params)
    gaps = clearance(paths.xy, obs.obstacles, p.dt, p.params.radius)
    costs = p._costs(obs, paths, gaps)
    r = p.last_risk_result
    assert np.all(r.samples == 128) and np.unique(r.hits).size == 1
    assert r.upper[0] == clopper_pearson_interval(int(r.hits[0]), 128, checkpoints=(128,)).upper
    assert r.upper[0] > r.probability[0]
    np.testing.assert_allclose(costs - p.last_candidate_costs, risk_penalty(r.upper, .05, 12, 18))
    before = deepcopy(p.risk_rng.bit_generator.state)
    debug = p._debug(obs, Rollout(paths.xy[:1], paths.heading[:1], paths.controls[:1]))
    assert p.risk_rng.bit_generator.state != before
    assert debug.risk_evaluations == 9 * 128 and p.last_output_risk_result.samples[0] == 128


@pytest.mark.parametrize("name", ["BARA-Lite", "DRPA-Risk64"])
def test_pilot_planners_are_opt_in_and_reproducible(name):
    cfg = benchmark.load_config()
    cfg["simulation"]["max_steps"] = 5
    original = deepcopy(cfg)
    assert name not in benchmark.ALGORITHM_NAMES
    planner = benchmark.build_planner(name, 2, cfg)
    assert planner.escape_enabled and planner.adaptive_exploration == (name == "BARA-Lite")
    row = benchmark.run_episode("B", 2, name.lower(), cfg, trace=True)
    assert row["risk_evaluations"] == (0 if name == "BARA-Lite" else 5 * 33 * 64)
    assert row["config_mc_checkpoints"] == ("128" if name == "BARA-Lite" else "")
    assert "deadline_misses" not in row
    native = benchmark.run_episode("F", 2, name, cfg, trace=True)
    timely = benchmark.run_episode("F", 2, name, cfg, deadline_ms=1e6)
    assert native["actions"][0]["source"] == "plan"
    assert native["path_length_m"] == timely["path_length_m"]
    assert native["risk_evaluations"] == timely["risk_evaluations"]
    assert all(a["risk_evaluations"] <= 33 * 128 for a in native["actions"])
    assert cfg == original
