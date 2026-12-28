import numpy as np
import pytest
from scipy.stats import binomtest

from risk.confidence import (
    CHECKPOINTS,
    BinomialInterval,
    RiskDecision,
    classify_interval,
    clopper_pearson_interval,
)


@pytest.mark.parametrize("n", CHECKPOINTS)
@pytest.mark.parametrize("hits", [0, 1, 17, 64, 127, 128])
def test_cp_matches_scipy_with_three_look_union_bound(n, hits):
    if hits > n:
        pytest.skip("count is larger than this checkpoint")
    result = clopper_pearson_interval(hits, n)
    expected = binomtest(hits, n).proportion_ci(
        confidence_level=1 - (1 - 0.95) / len(CHECKPOINTS), method="exact"
    )
    assert isinstance(result, BinomialInterval)
    np.testing.assert_allclose([result.lower, result.upper], [expected.low, expected.high])
    assert result.trials == n and result.successes == hits


def test_zero_and_all_hits_keep_exact_probability_endpoints():
    zero = clopper_pearson_interval(0, 128)
    all_hits = clopper_pearson_interval(128, 128)
    assert zero.lower == 0 and all_hits.upper == 1
    assert zero.upper > 0 and all_hits.lower < 1


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [(0.0, 0.05, RiskDecision.SAFE),
     (0.05, 0.20, RiskDecision.UNDETERMINED),
     (0.051, 0.20, RiskDecision.DANGEROUS)],
)
def test_three_state_endpoint_rule(lower, upper, expected):
    assert classify_interval(lower, upper, 0.05) is expected


def test_interval_object_can_be_classified_and_unpacked():
    interval = clopper_pearson_interval(0, 128)
    lower, upper = interval
    assert classify_interval(interval, threshold=0.05) is RiskDecision.SAFE
    assert (lower, upper) == (interval.lower, interval.upper)


@pytest.mark.parametrize("args", [(0, 0), (2, 1), (-1, 2), (True, 2)])
def test_invalid_counts(args):
    with pytest.raises(ValueError):
        clopper_pearson_interval(*args)


def test_non_checkpoint_is_rejected_to_preserve_planned_look_guarantee():
    with pytest.raises(ValueError):
        clopper_pearson_interval(64, 64)

