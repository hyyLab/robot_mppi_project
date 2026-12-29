import numpy as np
import pandas as pd

from evaluation.statistics import (
    bootstrap_ci, paired_bootstrap_ci, paired_comparisons, proportion_ci,
    summarize_dataframe, wilson_interval,
)


def test_bootstrap_is_reproducible_and_paired():
    first = np.array([1., 2., 3., 4.])
    second = np.array([0., 1., 2., 2.])
    assert bootstrap_ci(first, n_resamples=500, seed=5000) == bootstrap_ci(
        first, n_resamples=500, seed=5000
    )
    result = paired_bootstrap_ci(first, second, n_resamples=500)
    assert result["difference"] == 1.25
    assert result["ci_low"] <= result["difference"] <= result["ci_high"]


def test_wilson_and_summary_include_intervals():
    low, high = wilson_interval(3, 10)
    assert 0 <= low < 0.3 < high <= 1
    assert proportion_ci([1, 0, 1, 1])[0] > low
    frame = pd.DataFrame([
        {"scenario": "A", "seed": 0, "algorithm": "MPPI", "reached": 1, "collision": 0, "path_length_m": 2.0},
        {"scenario": "A", "seed": 1, "algorithm": "MPPI", "reached": 0, "collision": 1, "path_length_m": 3.0},
    ])
    summary = summarize_dataframe(frame, metric_columns=["path_length_m"])
    assert summary.iloc[0]["success_rate"] == 0.5
    assert "path_length_m_ci_low" in summary
    assert summary.iloc[0]["collision_rate_ci_high"] <= 1


def test_pairing_is_by_scenario_and_seed():
    frame = pd.DataFrame([
        {"scenario": "A", "seed": 0, "algorithm": "MPPI", "reached": 1, "path_length_m": 3.0},
        {"scenario": "A", "seed": 0, "algorithm": "BARA-budget", "reached": 1, "path_length_m": 2.0},
        {"scenario": "A", "seed": 1, "algorithm": "MPPI", "reached": 1, "path_length_m": 4.0},
        {"scenario": "A", "seed": 1, "algorithm": "BARA-budget", "reached": 0, "path_length_m": 5.0},
    ])
    result = paired_comparisons(frame, baseline="MPPI", metrics=["path_length_m"],
                                n_resamples=100)
    assert len(result) == 1
    assert result.iloc[0]["n"] == 2
    assert result.iloc[0]["difference"] == 0.0
