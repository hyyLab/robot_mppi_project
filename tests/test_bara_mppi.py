import numpy as np
import pytest

from algorithms.bara_mppi import BARAMPPI, STRATEGIES
from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation
from scripts.phase3_validate import build_planner, load_config


def make_observation():
    return Observation(
        RobotState(),
        (ObstacleState(0.75, 0.1, 0.2, 0.0, -0.05),),
        (3.0, 0.0),
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_all_budget_strategies_return_plan_and_audit(strategy):
    planner = BARAMPPI(
        RobotParams(), 0.1, np.random.default_rng(23),
        risk_rng=np.random.default_rng(8),
        horizon=6, num_samples=12, budget_strategy=strategy,
        velocity_sigma=0.12, geometry_screen=False,
    )
    command, debug = planner.plan(make_observation())
    assert len(command) == 2
    assert np.all(np.isfinite(command))
    assert planner.last_risk_result is not None
    assert planner.last_step_samples.shape == (12,)
    assert np.all((planner.last_step_samples >= 128) & (planner.last_step_samples <= 1024))
    assert debug.risk_evaluations == (
        planner.last_risk_result.total_risk_evaluations
        + planner.last_output_risk_result.total_risk_evaluations
    )


def test_uniform_uses_full_checkpoint_for_each_candidate_when_geometry_disabled():
    planner = BARAMPPI(
        RobotParams(), 0.1, np.random.default_rng(1),
        risk_rng=np.random.default_rng(2), horizon=4, num_samples=5,
        budget_strategy="uniform", geometry_screen=False,
    )
    planner.plan(make_observation())
    assert np.all(planner.last_step_samples == 1024)


def test_empty_scene_has_zero_mc_work_and_safe_probability():
    planner = BARAMPPI(
        RobotParams(), 0.1, np.random.default_rng(3),
        risk_rng=np.random.default_rng(4), horizon=4, num_samples=5,
    )
    obs = Observation(RobotState(), (), (3.0, 0.0))
    _, debug = planner.plan(obs)
    assert debug.predicted_collision_probability == 0
    assert debug.risk_evaluations == 0
    assert np.all(planner.last_step_samples == 0)


def test_phase3_builder_exposes_bara_alias_and_default_threshold_strategy():
    planner = build_planner("BARA-MPPI", 0, load_config())
    assert isinstance(planner, BARAMPPI)
    assert planner.budget_strategy == "threshold"


def test_invalid_strategy_is_rejected():
    with pytest.raises(ValueError):
        BARAMPPI(RobotParams(), 0.1, np.random.default_rng(1), budget_strategy="bad")

