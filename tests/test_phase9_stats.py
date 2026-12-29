"""Small balanced fixtures for the 9.4 paired design, no simulator calls."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from evaluation.phase9_ablation import comparisons, summarize


def episodes(n_seeds=2):
    rows = []
    for scene, seed, name, mode in product("ABCDEF", range(n_seeds), "xyz", ("native", "deadline")):
        limited = mode == "deadline"
        success = int(name == "x" and seed % 2 == limited)
        hit = int(not success and scene == "F" and name == "x")
        steps = 10 if success else 30
        gap = -.1 if hit else .2
        rows.append(dict(
            scenario=scene, seed=seed, algorithm=name, mode=mode, reached=success,
            collision=hit, timeout=1-success-hit, continuous_collision=hit,
            continuous_only=0, interframe_crossing=0, steps=steps, sim_time_s=steps*.05,
            task_completion_time_s=steps*.05, min_clearance_m=gap+.01,
            continuous_min_clearance_m=gap, planning_time_mean_ms=1+2*success,
            planning_time_p95_ms=5+2*success, planning_time_max_ms=9,
            risk_evaluations=steps * (1+success), deadline_misses=1 if limited else None,
            through=2 if scene == "B" else 0, outside=int(scene == "B" and success),
            blocked=0, guide_steps=3, relaxed_steps=2, failed_guides=0,
            flank_steps=4 if scene == "E" else 0,
        ))
    return pd.DataFrame(rows).sample(frac=1, random_state=43)


def test_summary_separates_step_weights_conditional_times_and_paired_losses():
    s = summarize(episodes()).set_index(["mode", "algorithm", "scenario"])
    assert len(s) == 2 * 3 * 8
    row = s.loc["deadline", "x", "CDF"]
    assert (row.n, row.reached, row.collision, row.timeout) == (6, 3, 1, 2)
    assert row.steps == 120 and row.deadline_misses == 6 and row.miss_rate == .05
    assert (row.lost, row.gained, row.net_loss) == (3, 3, 0)
    assert row.episode_mean_ms == 2 and row.episode_p95_mean_ms == 6
    assert row.risk_per_step == 1.5
    assert row.completion_s == .5 and row.sim_time_s == 1
    assert row.mean_gap_m == pytest.approx(.15) and row.min_gap_m == -.1
    assert row.mean_discrete_gap_m == pytest.approx(.16)
    assert row.min_discrete_gap_m == pytest.approx(-.09)
    native = s.loc["native", "x", "all"]
    assert np.isnan(native.miss_rate)
    assert (native.through, native.outside, native.flank_steps, native.guide_steps) == (4, 1, 8, 36)
    assert np.isnan(s.loc[("native", "y", "E"), "completion_s"])


def test_pooled_family_spans_both_modes_metrics_and_pairs():
    data = episodes(6)
    data["reached"] = data.algorithm.eq("x")
    data["collision"] = 0
    data["timeout"] = 1 - data.reached
    pairs = [("x", "y"), ("y", "z")]
    result = comparisons(data, pairs)
    assert len(result) == 2 * 2 * 2 * 3
    exploratory = result.scenario != "all"
    assert result.loc[exploratory, ["mcnemar_holm_p", "seed_swap_holm_p"]].isna().all().all()
    primary = result[~exploratory].set_index(["mode", "algorithm", "metric"])
    row = primary.loc["native", "x", "reached"]
    assert row.algorithm_only == 36 and row.baseline_only == 0
    assert row.difference == row.ci_low == row.ci_high == 1
    assert row.mcnemar_p == 2**-35 and row.seed_swap_p == 2**-5
    assert row.mcnemar_holm_p == 8 * row.mcnemar_p
    assert row.seed_swap_holm_p == 8 * row.seed_swap_p
    assert primary.loc[("deadline", "y", "collision"), "seed_swap_holm_p"] == 1


def test_bootstrap_resamples_intact_seed_blocks_and_preserves_direction():
    # One whole seed contributes six discordances. The other contributes zero.
    result = comparisons(episodes(), [("y", "x")])
    row = result.query("mode == 'native' and metric == 'reached' and scenario == 'all'").iloc[0]
    assert (row.difference, row.ci_low, row.ci_high) == (-.5, -1., 0.)
    assert row.mcnemar_p == 1/32 and row.seed_swap_p == 1


@pytest.mark.parametrize("defect", ["missing", "duplicate", "missing_mode", "mismatched_seeds"])
def test_incomplete_pairs_never_enter_statistics(defect):
    data = episodes()
    if defect == "missing":
        data = data.iloc[:-1]
    elif defect == "duplicate":
        data = pd.concat([data, data.iloc[:1]])
    elif defect == "missing_mode":
        data = data[data["mode"] == "native"]
    else:
        data.loc[data["mode"] == "deadline", "seed"] += 1
    with pytest.raises(ValueError):
        summarize(data)
    with pytest.raises(ValueError):
        comparisons(data, [("x", "y")])
