import numpy as np

from algorithms.base import clearance, rollout
from algorithms.drpa_mppi import DRPAMPPI
from algorithms.drpa_risk import DRPARisk64
from algorithms.risk_mppi import RiskMPPI
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation


def test_no_static_blocker_replays_fixed_risk_planner():
    obs = Observation(RobotState(), (ObstacleState(0.8, 0.2, 0.25, 0, -0.2),), (4, 0))

    def make(cls):
        return cls(RobotParams(), 0.1, np.random.default_rng(11),
                   risk_rng=np.random.default_rng(12), horizon=10, num_samples=8)

    combined, baseline = make(DRPARisk64), make(RiskMPPI)
    for _ in range(4):
        action, debug = combined.plan(obs)
        assert (action, debug) == baseline.plan(obs)
        assert debug.risk_evaluations == (8 + 1) * 64
        np.testing.assert_array_equal(combined.mean, baseline.mean)


def test_guided_cost_includes_fixed_risk_with_independent_control_stream():
    p = DRPARisk64(RobotParams(), 0.1, np.random.default_rng(11),
                   progress_window=2, horizon=10, num_samples=2)
    assert p.mc_samples == 64 and p.escape_enabled and not p.adaptive_exploration
    assert p.rng.bit_generator.state == np.random.default_rng(11).bit_generator.state
    obs = Observation(RobotState(), (ObstacleState(0.8, 0, 0.25, 0, 0),), (4, 0))
    for _ in range(3):
        p.mean[:] = 0
        p.plan(obs)
    assert p.escape_count == 1 and p.escape_target is not None

    # The first candidate enters the obstacle. The second remains stationary.
    requests = np.zeros((2, 10, 2))
    requests[0, :, 0] = 1.0
    paths = rollout(obs.robot, requests, p.dt, p.params)
    gaps = clearance(paths.xy, obs.obstacles, p.dt, p.params.radius)
    guided = DRPAMPPI._costs(p, obs, paths, gaps)
    np.testing.assert_allclose(p._costs(obs, paths, gaps) - guided,
                               [p.soft_weight + p.hard_weight, 0])
