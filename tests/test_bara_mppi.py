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


@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("escape", [False, True])
def test_independent_switches_during_stall(budget, adaptive, escape):
    p = BARAMPPI(
        RobotParams(), 0.05, np.random.default_rng(6), horizon=8, num_samples=5,
        risk_budget_enabled=budget, adaptive_exploration=adaptive, escape_enabled=escape,
        progress_window=2, geometry_screen=False, mc_checkpoints=(8, 16),
    )
    obs = Observation(RobotState(), (ObstacleState(0.8, 0, 0.25, 0, 0),), (5, 0))
    for _ in range(3):
        p.mean[:] = 0
        _, debug = p.plan(obs)
    assert (p.escape_target is not None) == escape
    assert p.last_variance_scale == pytest.approx(1.4375 if adaptive else 1.0)
    assert (debug.risk_evaluations > 0) == budget
    assert (debug.predicted_collision_probability is not None) == budget
    assert (p.last_risk_result is not None) == budget
    assert (p.last_output_risk_result is not None) == budget
    assert len(p.last_step_samples) == (5 if budget else 0)
    assert p.last_plan_xy.shape == (1, 8, 2)


@pytest.mark.parametrize("name,adaptive,escape", [
    ("MPPI", False, False), ("AdaptiveMPPI", True, False), ("DRPAMPPI", False, True),
])
def test_budget_off_matches_standalone_planners(name, adaptive, escape):
    cfg = load_config()
    cfg["bara"].update(risk_budget_enabled=False, adaptive_exploration=adaptive,
                       escape_enabled=escape)
    standalone = build_planner(name, 0, cfg)
    combined = build_planner("BARA", 0, cfg)
    for _ in range(5):
        assert standalone.plan(make_observation()) == combined.plan(make_observation())
        np.testing.assert_array_equal(standalone.mean, combined.mean)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_full_combination_keeps_budget_strategy_and_control_stream(strategy):
    p = BARAMPPI(RobotParams(), 0.1, np.random.default_rng(23), horizon=6, num_samples=12,
                 budget_strategy=strategy, adaptive_exploration=True, escape_enabled=True,
                 geometry_screen=False, mc_checkpoints=(16, 32))
    initial = np.random.default_rng(23)
    assert p.rng.bit_generator.state == initial.bit_generator.state
    p.plan(make_observation())
    assert p.last_risk_result.strategy == strategy
    assert p.last_output_risk_result.strategy == "threshold"
    assert p.last_variance_scale > 1
    assert p.escape_count == 0


def test_defaults_only_enable_phase_four_budget():
    p = build_planner("BARA", 0, load_config())
    assert p.risk_budget_enabled and p.budget_strategy == "threshold"
    assert not p.adaptive_exploration and not p.escape_enabled
    assert p.risk_evaluator.checkpoints == (128, 384, 1024)
    with pytest.raises(ValueError, match="risk_budget_enabled"):
        BARAMPPI(RobotParams(), 0.1, np.random.default_rng(1), risk_budget_enabled="false")
