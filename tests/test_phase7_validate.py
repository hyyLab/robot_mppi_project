"""Offline verification and independent numeric replay checks."""

from types import SimpleNamespace

import pandas as pd
import pytest

from environment.obstacles import ObstacleState
from environment.robot import RobotState
from environment.simulator import Observation
from experiments.benchmark import load_config
from scripts import phase7_validate as verify


def test_grid_detects_wrong_seed_and_inconsistent_outcomes(monkeypatch):
    monkeypatch.setattr(verify, "SCENARIO_NAMES", ("A",))
    monkeypatch.setattr(verify, "ALGORITHM_NAMES", ("MPPI",))
    data = pd.DataFrame([dict(scenario="A", seed=1, algorithm="MPPI", outcome="timeout",
                              reached=0, collision=0, timeout=1)])
    verify.check_grid(data, range(1, 2))
    with pytest.raises(ValueError, match="keys"):
        verify.check_grid(data, range(2, 3))
    with pytest.raises(ValueError, match="outcomes"):
        verify.check_grid(data.assign(outcome="reached"), range(1, 2))


def test_audit_detects_missing_crossing_and_wrong_sign():
    data = pd.DataFrame([dict(interframe_crossing=1, discrete_collision=0, collision=0,
                              continuous_collision=1, continuous_only=1, min_clearance_m=0.1,
                              continuous_min_clearance_m=-0.1, continuous_min_time_s=0.4,
                              crossing_time_s=0.4, crossing_min_clearance_m=-0.1, sim_time_s=1)])
    verify.check_audit(data)
    with pytest.raises(ValueError, match="audit"):
        verify.check_audit(data.assign(crossing_time_s=None))
    with pytest.raises(ValueError, match="audit"):
        verify.check_audit(data.assign(continuous_min_clearance_m=0.1))


def test_independent_replay_confirms_or_rejects_recorded_gap(monkeypatch):
    class Segment:
        def __init__(self, *args, **kwargs):
            self.dt = 0.05
            self.robot_params = kwargs['robot_params']
            obstacle = ObstacleState(0, 0.1, 0.25, 0, 0)
            self.trajectory = [Observation(RobotState(x), (obstacle,), (10, 0)) for x in (-1, 1)]

        def reset(self, seed):
            return self.trajectory[0], False, {}

        def step(self, command):
            return self.trajectory[1], True, {}

    monkeypatch.setattr(verify, "Simulator", Segment)
    row = SimpleNamespace(algorithm="MPPI", seed=41, scenario="A", outcome="reached",
                          crossing_time_s=0.025, crossing_min_clearance_m=-0.4,
                          crossing_obstacle_index=0)
    sim = verify._replay(row, load_config())
    evidence = verify.replay_crossing(row, sim)
    assert evidence["clearance0_m"] > 0 and evidence["clearance1_m"] > 0
    assert evidence["crossing_min_clearance_m"] == pytest.approx(-0.4)
    row.crossing_min_clearance_m = -0.25
    with pytest.raises(ValueError, match="disagrees"):
        verify.replay_crossing(row, sim)
