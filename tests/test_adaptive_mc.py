import numpy as np
import pytest

from environment.obstacles import ObstacleState
from risk.adaptive_mc import AdaptiveMCEvaluator, geometric_bounds
from risk.confidence import RiskDecision


def sampler_with_rates(rates):
    rates = np.asarray(rates, dtype=float)
    calls = []

    def sample(indices, count):
        indices = np.asarray(indices)
        calls.append((indices.copy(), count))
        # A deterministic prefix makes the result reproducible across stages.
        out = np.zeros((len(indices), count), dtype=bool)
        for row, i in enumerate(indices):
            out[row] = np.arange(count) < int(round(rates[i] * count))
        return out

    sample.calls = calls
    return sample


def test_clear_geometry_is_zero_mc_and_empty_scene_is_safe():
    xy = np.zeros((2, 4, 2))
    sampler = sampler_with_rates([1, 1])
    result = AdaptiveMCEvaluator(velocity_sigma=0.0, rng=np.random.default_rng(4)).evaluate(
        xy, sampler=sampler
    )
    assert result.samples.tolist() == [0, 0]
    assert result.decisions == (RiskDecision.SAFE, RiskDecision.SAFE)
    assert sampler.calls == []


def test_nominal_penetration_with_deterministic_forecast_is_zero_mc_danger():
    xy = np.zeros((1, 3, 2))
    obstacle = (ObstacleState(0.1, 0, 0.25, 0, 0),)
    result = AdaptiveMCEvaluator(velocity_sigma=0.0).evaluate(xy, obstacle, radius=0.25)
    estimate = result.estimates[0]
    assert estimate.samples == 0
    assert estimate.decision is RiskDecision.DANGEROUS
    assert estimate.lower == estimate.upper == 1.0


def test_threshold_early_stop_uses_upper_for_safe_and_lower_for_danger():
    xy = np.zeros((3, 2, 2))
    sampler = sampler_with_rates([0.0, 1.0, 0.06])
    result = AdaptiveMCEvaluator(velocity_sigma=0.0).evaluate(
        xy, sampler=sampler, geometry=False
    )
    assert result.samples.tolist()[:2] == [128, 128]
    assert result.decisions[:2] == (RiskDecision.SAFE, RiskDecision.DANGEROUS)
    # Six percent remains above the threshold's conservative upper/lower test
    # at the first look and therefore receives all planned checkpoints.
    assert result.samples[2] == 1024
    assert result.estimates[2].decision is RiskDecision.UNDETERMINED
    assert [u.checkpoint for u in result.updates] == [128, 384, 1024]
    assert result.total_risk_evaluations == int(result.samples.sum())


def test_zero_hit_path_stops_at_first_checkpoint_and_records_audit_fields():
    xy = np.zeros((1, 2, 2))
    sampler = sampler_with_rates([0.0])
    result = AdaptiveMCEvaluator(velocity_sigma=0.0).evaluate(xy, sampler=sampler, geometry=False)
    estimate = result.estimates[0]
    assert estimate.samples == 128
    assert estimate.hits == 0
    assert estimate.upper <= 0.05
    assert estimate.risk_evaluations == 128
    assert estimate.elapsed_ms >= 0
    assert result.updates[0].risk_evaluations == 128


def test_boundary_keeps_only_threshold_neighbours_for_next_batch():
    xy = np.zeros((4, 2, 2))
    sampler = sampler_with_rates([0.0, 0.02, 0.05, 1.0])
    result = AdaptiveMCEvaluator(velocity_sigma=0.0).evaluate(
        xy, sampler=sampler, strategy="boundary", geometry=False
    )
    assert result.updates[0].active_count == 4
    # Safe and dangerous arms stop at 128. Only the two unresolved arms are
    # eligible for the boundary-neighbour continuation.
    assert result.samples[0] == 128 and result.samples[3] == 128
    assert np.all(result.samples[1:] >= 128)
    assert np.all(result.samples <= 1024)


def test_geometry_bounds_are_conservative_and_validate_shape():
    xy = np.array([[[1.0, 0.0], [1.0, 0.0]]])
    obstacle = (ObstacleState(0, 0, 0.25, 0, 0),)
    lower, upper = geometric_bounds(xy, obstacle, 0.1, 0.25, 0.0)
    assert lower[0] == upper[0] == 0
    with pytest.raises(ValueError):
        geometric_bounds(np.zeros((2, 2)), obstacle, 0.1, 0.25, 0.1)

