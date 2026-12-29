"""Checks for pooled and scene-specific inference on paired benchmark rows."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from evaluation.statistics import bootstrap_ci
from experiments import benchmark
from evaluation.validation import clustered_comparisons, clustered_rates, holm


def episodes():
    # Four seeds, all discordant pairs belong to the same two seeds.
    rows = []
    for seed, scene, algorithm in product(range(4), "ABC", ["MPPI", "DWA", "BARA-full"]):
        gained = algorithm == "BARA-full" and seed < 2
        rows.append(dict(scenario=scene, seed=seed, algorithm=algorithm, reached=int(gained),
                         collision=int(algorithm == "MPPI" and seed < 2),
                         path_length_m=seed + 0.5 * gained))
    return pd.DataFrame(rows).sample(frac=1, random_state=101)


def test_seed_blocks_exact_discordances_and_two_holm_families():
    table = clustered_comparisons(episodes()).set_index(["scenario", "baseline", "metric"])
    row = table.loc[("all", "MPPI", "reached")]
    assert row.n == 12 and row.n_seeds == 4 and row.difference == 0.5
    assert (row.ci_low, row.ci_high) == bootstrap_ci([1, 1, 0, 0])
    assert row.full_only == 6 and row.baseline_only == 0
    assert row.mcnemar_p == 2 / 64 and row.mcnemar_holm_p == 4 * 2 / 64
    assert row.seed_swap_p == 0.5 and row.seed_swap_holm_p == 1
    collision = table.loc[("all", "MPPI", "collision")]
    assert collision.difference == -0.5 and collision.baseline_only == 6
    tied = table.loc[("all", "DWA", "collision")]
    assert tied.mcnemar_p == tied.seed_swap_p == tied.mcnemar_holm_p == 1
    single = table.loc[("C", "MPPI", "reached")]
    assert single.mcnemar_p == 0.5 and np.isnan(single.mcnemar_holm_p)
    path = table.loc[("all", "MPPI", "path_length_m")]
    assert path.difference == 0.25 and np.isnan(path.mcnemar_p)


def test_seed_swap_with_unequal_weights_and_opposite_directions():
    data = episodes()
    data["reached"] = 0
    data.loc[(data.algorithm == "BARA-full") & ((data.seed == 0) |
             ((data.seed == 1) & (data.scenario != "A"))), "reached"] = 1
    data.loc[(data.algorithm == "DWA") & (data.seed == 2) & (data.scenario == "A"), "reached"] = 1
    table = clustered_comparisons(data)
    row = table.query("scenario == 'all' and baseline == 'DWA' and metric == 'reached'").iloc[0]
    permutations = [abs(3 * a + 2 * b + c) for a, b, c in product([-1, 1], repeat=3)]
    assert row.seed_swap_p == np.mean(np.array(permutations) >= 4)
    assert row.mcnemar_p == 14 / 64


def test_clustered_rates_count_all_episodes():
    data = episodes()
    data["continuous_collision"] = data.collision
    rates = clustered_rates(data).set_index(["algorithm", "metric"])
    row = rates.loc[("MPPI", "continuous_collision")]
    assert row["count"] == 6 and row.rate == 0.5 and row.n_seeds == 4
    assert (row.ci_low, row.ci_high) == (0, 1)


def test_holm_keeps_input_order_and_enforces_monotonicity():
    assert holm([0.04, 0.01, 1, 0.011]) == pytest.approx([0.08, 0.04, 1, 0.04])
    with pytest.raises(ValueError):
        holm([0, np.nan])


def test_incomplete_duplicate_or_invalid_pairs_are_rejected():
    data = episodes()
    for bad in (data.iloc[:-1], pd.concat([data, data.iloc[:1]]), data.assign(reached=np.nan),
                data.assign(collision=2), data.assign(path_length_m=np.inf)):
        with pytest.raises(ValueError):
            clustered_comparisons(bad)


def test_phase7_outputs_resume_across_partial_seed_blocks(tmp_path, monkeypatch):
    out = tmp_path / "phase7_benchmark"
    cfg = benchmark.load_config()
    cfg["simulation"]["max_steps"] = 1
    args = dict(cfg=cfg, scenarios=["A", "F"], algorithms=["MPPI", "full"],
                seeds=[41, 42], out=out)
    run = benchmark.run_episode
    keys = []

    def interrupt(scene, seed, algorithm, config):
        if len(keys) == 5:
            raise InterruptedError
        keys.append((scene, seed, algorithm))
        return run(scene, seed, algorithm, config)

    monkeypatch.setattr(benchmark, "run_episode", interrupt)
    with pytest.raises(InterruptedError):
        benchmark.run_benchmark(**args)
    assert len(pd.read_csv(out / "phase7_benchmark_episodes.csv")) == 5

    def complete(scene, seed, algorithm, config):
        assert (scene, seed, algorithm) not in keys
        return run(scene, seed, algorithm, config)

    monkeypatch.setattr(benchmark, "run_episode", complete)
    benchmark.run_benchmark(**args)
    for path in out.glob("phase7_benchmark*"):
        assert path.read_bytes() == (tmp_path / path.name).read_bytes()
    paired = pd.read_csv(out / "phase7_benchmark_paired.csv")
    primary = paired[paired.mcnemar_holm_p.notna()]
    assert len(primary) == 2 and primary.n.eq(4).all() and primary.n_seeds.eq(2).all()
    assert primary.mcnemar_holm_p.eq(1).all()
    overall = pd.read_csv(out / "phase7_benchmark_overall.csv")
    assert overall[overall.metric == "timeout"]["count"].tolist() == [4, 4]
    summary = pd.read_csv(out / "phase7_benchmark_summary.csv")
    assert len(summary) == 4 and summary.continuous_collision_count.sum() == 0
    failures = pd.read_csv(out / "phase7_benchmark_failures.csv")
    assert len(failures) == 8 and failures.continuous_only.sum() == 0
