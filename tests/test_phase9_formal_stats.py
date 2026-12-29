"""Synthetic complete blocks exercise 9.5 inference without running planners."""

from itertools import product

import pandas as pd
import pytest

from evaluation.phase9_formal import ALGORITHMS, BASELINES, comparisons
from evaluation.statistics import bootstrap_ci


def episodes(batch="first"):
    start = 0 if batch == "first" else 1000
    keys = product("ABCDEF", range(start, start + 30), ALGORITHMS, ("native", "deadline"))
    frame = pd.DataFrame(keys, columns=["scenario", "seed", "algorithm", "mode"])
    frame["batch"] = batch
    # All six scenes of half the seeds are discordant in the first batch.
    success = (frame.algorithm == "Lite-Guide") & (frame.seed < 15)
    collision = (frame.algorithm == "MPPI") & (frame.seed >= 1000)
    return frame.assign(reached=success.astype(int), collision=collision.astype(int),
                        timeout=(~success & ~collision).astype(int),
                        continuous_collision=1)


def test_separate_24_test_families_and_seed_cluster_intervals():
    first = episodes()
    both = pd.concat([first, episodes("second")], ignore_index=True)
    result = comparisons(both.sample(frac=1, random_state=95))
    assert len(result) == 48 and set(result.scenario) == {"all"}
    assert set(result.algorithm) == {"Lite-Guide"} and set(result.baseline) == set(BASELINES)
    assert set(result.metric) == {"reached", "collision"}
    pd.testing.assert_frame_equal(result[result.batch == "first"], comparisons(first))
    table = result.set_index(["batch", "baseline", "mode", "metric"])
    row = table.loc["first", "MPPI", "native", "reached"]
    assert (row.n, row.n_seeds, row.algorithm_only, row.baseline_only) == (180, 30, 90, 0)
    assert row.difference == .5
    assert (row.ci_low, row.ci_high) == bootstrap_ci([1] * 15 + [0] * 15, seed=5000, n_resamples=5000)
    assert row.mcnemar_p == 2**-89 and row.mcnemar_holm_p == 24 * 2**-89
    assert row.seed_swap_p == 2**-14 and row.seed_swap_holm_p == 24 * 2**-14
    hit = table.loc["second", "MPPI", "deadline", "collision"]
    assert hit.difference == -1 and hit.baseline_only == 180
    assert hit.mcnemar_holm_p == 24 * 2**-179 and hit.seed_swap_holm_p == 24 * 2**-29


@pytest.mark.parametrize("defect", [
    lambda frame: frame[frame.seed != 0],
    lambda frame: frame.assign(seed=frame.seed + 1),
    lambda frame: frame[frame.scenario != "A"],
    lambda frame: frame[frame.algorithm != "MPPI"],
    lambda frame: frame.assign(batch="unknown"),
    lambda frame: frame.assign(batch=None),
    lambda frame: frame.iloc[:-1],
    lambda frame: pd.concat([frame, frame.iloc[:1]]),
])
def test_reject_even_balanced_subsets_or_wrong_historical_keys(defect):
    with pytest.raises(ValueError):
        comparisons(defect(episodes()))
