import numpy as np
import pytest

from algorithms.base import clearance, rollout
from algorithms.mppi import MPPI, trajectory_cost
from algorithms.risk_mppi import RiskMPPI, collision_probability, risk_penalty
from environment.obstacles import Obstacle, ObstacleState
from environment.robot import RobotParams, RobotState
from environment.scenarios import Scenario
from environment.simulator import Observation, Simulator


def planner(**kwargs):
    return RiskMPPI(RobotParams(), 0.1, np.random.default_rng(23),
                    risk_rng=np.random.default_rng(8), **kwargs)


def probability(xy, obstacles, sigma=0.15):
    return collision_probability(
        xy, obstacles, 0.5, 0.25, np.random.default_rng(9), 80, sigma
    )


def test_empty_static_tangency_and_certain_collision():
    xy = np.array([[[0., 0.]], [[0.5, 0.]], [[2., 0.]]])
    np.testing.assert_array_equal(probability(xy, ()), [0, 0, 0])
    static = ObstacleState(0, 0, 0.25, 0, 0)
    np.testing.assert_array_equal(probability(xy, (static,)), [1, 0, 0])


def test_joint_event_matches_explicit_shared_worlds_in_space_and_time():
    xy = np.array([[[0., 0.], [0., 0.]], [[1., 0.], [1.1, 0.]], [[4., 0.], [4., 0.]]])
    obstacles = (ObstacleState(-1, 0, 0.25, 0.52, 0),
                 ObstacleState(0.5, 1, 0.25, 0, -0.9))
    rng = np.random.default_rng(9)
    # One velocity error per obstacle per world, retained across time.
    expected = np.zeros((len(xy), 80), dtype=bool)
    for obj in obstacles:
        errors = rng.normal(0, 0.15, size=(80, 2))
        for world, error in enumerate(errors):
            for t, k in enumerate((0.5, 1.0)):
                position = (obj.x, obj.y) + k * (error + (obj.vx, obj.vy))
                dist = np.linalg.norm(xy[:, t] - position, axis=1)
                expected[:, world] |= dist < (obj.radius + 0.25)
    p = probability(xy, obstacles)
    np.testing.assert_allclose(p, expected.mean(axis=1))
    assert 0 < p[0] < 1 and 0 < p[1] < 1 and p[2] == 0


def test_risk_penalty_is_soft_and_threshold_is_strict():
    p = np.array([0, 0.05, 0.051, 1])
    np.testing.assert_allclose(risk_penalty(p, 0.05, 10, 30), [0, 0.5, 30.51, 40])


def test_risk_enters_each_candidate_cost_before_weighting():
    p = planner(horizon=10, num_samples=2, velocity_sigma=0)
    obs = Observation(RobotState(), (ObstacleState(1, 0.1, 0.25, 0, -0.1),), (3, 0))
    requests = np.zeros((2, 10, 2))
    requests[0, :, 0] = 1
    paths = rollout(obs.robot, requests, p.dt, p.params)
    gaps = clearance(paths.xy, obs.obstacles, p.dt, p.params.radius)
    delta = p._costs(obs, paths, gaps) - trajectory_cost(obs, paths, gaps)
    assert delta == pytest.approx([p.soft_weight + p.hard_weight, 0])


def test_same_frame_different_true_futures_same_plan_and_replay():
    outputs = []
    futures = []
    for motion in ("linear", "sudden_turn"):
        obj = Obstacle(1, -1, 0.2, vy=1, motion=motion, turn_time=0.1)
        sim = Simulator(Scenario(RobotState(), (4, 0), (obj,)), dt=0.1)
        obs, _, _ = sim.reset(seed=3)
        u, debug = planner(num_samples=20, mc_samples=25).plan(obs)
        outputs.append((u, debug))
        assert debug.risk_evaluations == 21 * 25
        assert 0 <= debug.predicted_collision_probability <= 1
        for _ in range(2):
            obs, _, _ = sim.step(u)
        futures.append(obs.obstacles)
    assert outputs[0] == outputs[1]
    assert futures[0] != futures[1]


def test_predicted_collision_is_not_an_executed_collision():
    scene = Scenario(RobotState(v=1), (4, 0), (Obstacle(0.7, 0, 0.25),))
    sim = Simulator(scene, dt=0.1)
    obs, _, _ = sim.reset()
    u, debug = planner(horizon=4).plan(obs)
    assert debug.predicted_collision_probability == 1
    _, done, info = sim.step(u)
    assert not done and not info["collision"]


def test_independent_risk_stream_preserves_control_draws():
    p = planner(soft_weight=0, hard_weight=0, num_samples=10)
    q = MPPI(RobotParams(), 0.1, np.random.default_rng(23), num_samples=10)
    obs = Observation(RobotState(), (ObstacleState(1, 1, 0.2, 0, -1),), (3, 1))
    for _ in range(3):
        assert p.plan(obs)[0] == pytest.approx(q.plan(obs)[0])


@pytest.mark.parametrize("kw", [
    {"mc_samples": 0}, {"collision_threshold": 1.5}, {"collision_threshold": -0.01},
    {"velocity_sigma": -1}, {"soft_weight": np.nan}, {"hard_weight": -1},
])
def test_invalid_risk_parameters(kw):
    with pytest.raises(ValueError):
        planner(**kw)
