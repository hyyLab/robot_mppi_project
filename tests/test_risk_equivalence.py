"""Numerical contracts for the original candidate-local BARA risk model."""

from math import exp

import numpy as np
import pytest

from environment.obstacles import ObstacleState
from risk.adaptive_mc import AdaptiveMCEvaluator, _builtin_sampler, geometric_bounds
from risk.confidence import classify_interval, clopper_pearson_interval


# At t=1 and t=2 the moving centres have |x|=1 and 7/8, respectively.
OBSTACLES = (
    ObstacleState(1.125, 0, 0.25, -0.125, 0),
    ObstacleState(0, 5, 0.25, 0, 0),
    ObstacleState(-1.125, 0, 0.25, 0.125, 0),
)


@pytest.mark.parametrize("sigma", [0.0, 0.125])
def test_mixed_geometry_preserves_union_sum_and_penetration_bound(sigma):
    paths = np.repeat([[[0, 0]], [[0.5, 0]], [[0, 5.5]], [[0, 5.25]]], 2, axis=1)
    lower, upper = geometric_bounds(paths, OBSTACLES, 1.0, 0.25, sigma)
    penetration = 1 - exp(-0.5 * 0.5**2) if sigma else 1.0
    union = 2 * (exp(-8) + exp(-1.125)) if sigma else 0.0
    np.testing.assert_allclose(lower, [0, penetration, 0, 1], atol=1e-15, rtol=0)
    np.testing.assert_allclose(upper, [union, 1, 0, 1], atol=1e-15, rtol=0)
    # A tangent contact alone must never count as penetration.
    np.testing.assert_array_equal(
        geometric_bounds(paths[2:], OBSTACLES[1:2], 1.0, 0.25, sigma), [[0, 1], [0, 1]]
    )


def test_two_sampler_batches_keep_candidate_and_obstacle_draw_order():
    # Exercise a batch boundary and a sparse, reordered continuation.
    paths = np.zeros((67, 2, 2))
    paths[:, 1, 0] = np.linspace(-0.25, 0.25, len(paths))
    paths[-2:, :, 1] = [[5.5], [5.25]]
    sample = _builtin_sampler(paths, OBSTACLES, 1.0, 0.25, 0.25, np.random.default_rng(91))
    seeds = np.random.default_rng(91).integers(0, 2**63, len(paths), dtype=np.int64)
    streams = [np.random.default_rng(seed) for seed in seeds]
    for ids, count in [(np.arange(67), 11), (np.array([65, 64, 2, 0, 66]), 23)]:
        # One velocity per moving disc and world, kept across both times.
        errors = np.array([streams[i].normal(0, 0.25, (2, count, 2)) for i in ids])
        hit = np.zeros((len(ids), count), dtype=bool)
        for obj, noise in zip(OBSTACLES, (errors[:, 0], np.zeros_like(errors[:, 0]), errors[:, 1])):
            for t in (1, 2):
                xy = (obj.x, obj.y) + t * (noise + (obj.vx, obj.vy))
                hit |= np.linalg.norm(xy - paths[ids, None, t - 1], axis=-1) < 0.5
        np.testing.assert_array_equal(sample(ids, count), hit)


def test_screening_still_advances_the_parent_stream_for_every_candidate():
    rng = np.random.default_rng(301)
    reference = np.random.default_rng(301)
    evaluator = AdaptiveMCEvaluator(rng=rng, checkpoints=(128, 384))
    for size in (32, 1):
        result = evaluator.evaluate(np.zeros((size, 2, 2)), OBSTACLES[1:2])
        assert result.total_risk_evaluations == 0
        reference.integers(0, 2**63, size=size, dtype=np.int64)
    assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("points,confidence", [((128,), 0.95), ((128, 384), 0.95), ((7, 13), 0.90)])
def test_all_final_hit_counts_match_scalar_confidence_intervals(points, confidence):
    n = points[-1]
    evaluator = AdaptiveMCEvaluator(checkpoints=points, confidence=confidence)
    offset = 0

    def fixed_stream(ids, count):
        nonlocal offset
        events = offset + np.arange(count) < ids[:, None]
        offset += count
        return events

    result = evaluator.evaluate(np.zeros((n + 1, 1, 2)), geometry=False,
                                sampler=fixed_stream, strategy="uniform")
    for k, estimate in enumerate(result.estimates):
        interval = clopper_pearson_interval(k, n, confidence, checkpoints=points)
        assert (estimate.hits, estimate.samples) == (k, n)
        assert (estimate.lower, estimate.upper) == (interval.lower, interval.upper)
        assert estimate.decision is classify_interval(interval)
