import numpy as np

from algorithms.base import PlanDebug
from environment.obstacles import Obstacle
from environment.robot import RobotState
from environment.scenarios import Scenario
from environment.simulator import Observation
from evaluation.metrics import compute_episode_metrics, evaluate_episode


def _frames():
    obs0 = Observation(RobotState(), (Obstacle(2, 0, 0.2),), (3, 0))
    obs1 = Observation(RobotState(x=1, v=1), (Obstacle(2, 0, 0.2),), (3, 0))
    obs2 = Observation(RobotState(x=2, v=1), (Obstacle(2, 0, 0.2),), (3, 0))
    return (obs0, obs1, obs2)


def test_episode_metrics_navigation_safety_and_compute():
    debug = [PlanDebug(32, 0.4, 0.1, 4), PlanDebug(32, 0.2, 0.02, 8)]
    row = compute_episode_metrics(
        _frames(), {"reached": True, "collision": False, "timeout": False},
        debug, [0.001, 0.002], dt=0.1, robot_radius=0.25, risk_threshold=0.05,
        wall_time_s=0.2,
    )
    assert row["outcome"] == "reached"
    assert row["steps"] == 2
    assert np.isclose(row["path_length_m"], 2.0)
    assert np.isclose(row["task_completion_time_s"], 0.2)
    assert row["actual_collision_count"] == 1
    assert np.isclose(row["mean_predicted_probability"], 0.06)
    assert row["fraction_over_threshold"] == 0.5
    assert row["risk_evaluations"] == 12
    assert row["planning_time_mean_ms"] == 1.5


def test_evaluate_episode_accepts_millisecond_timers():
    row = evaluate_episode(_frames(), {"reached": False, "collision": False, "timeout": True},
                           [], dt=0.1, plan_times_ms=[2, 4])
    assert row["outcome"] == "timeout"
    assert row["planning_time_mean_ms"] == 3.0
