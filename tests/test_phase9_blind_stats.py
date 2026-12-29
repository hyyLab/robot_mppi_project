"""Artificial observations only. No reserved seed is used as a test key."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation.phase9_blind import acceptance, comparisons
from evaluation.phase9_formal import ALGORITHMS, BASELINES


SEEDS = range(30)
LIMITS = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" /
                         "phase9_blind.yaml").read_text(encoding="utf-8"))["acceptance"]


def synthetic():
    keys = product("ABCDEF", SEEDS, ALGORITHMS, ("native", "deadline"))
    frame = pd.DataFrame(keys, columns=["scenario", "seed", "algorithm", "mode"])
    # Only native Lite-Guide succeeds on half the clusters, in all six scenes.
    win = (frame.algorithm == "Lite-Guide") & (frame.seed < 15) & (frame["mode"] == "native")
    hit = (frame.algorithm == "MPPI") & (frame["mode"] == "deadline")
    return frame.assign(batch="blind", reached=win.astype(int), collision=hit.astype(int),
                        timeout=(~win & ~hit).astype(int), continuous_collision=1)


def test_blind_pooled_families_exact_tails_and_cluster_intervals():
    table = comparisons(synthetic().sample(frac=1, random_state=96), SEEDS)
    assert len(table) == 24 and set(table.scenario) == {"all"}
    assert set(table.algorithm) == {"Lite-Guide"} and set(table.baseline) == set(BASELINES)
    assert set(table.metric) == {"reached", "collision"} and set(table.batch) == {"blind"}
    assert table.n.eq(180).all() and table.n_seeds.eq(30).all()
    table = table.set_index(["mode", "baseline", "metric"])
    hit = table.loc["deadline", "MPPI", "collision"]
    assert (hit.difference, hit.baseline_only, hit.algorithm_only) == (-1, 180, 0)
    assert hit.mcnemar_holm_p == 24 * 2**-179 and hit.seed_swap_holm_p == 24 * 2**-29
    row = table.loc["native", "MPPI", "reached"]
    assert (row.difference, row.algorithm_only, row.baseline_only) == (.5, 90, 0)
    assert row.mcnemar_p == 2**-89 and row.mcnemar_holm_p == 23 * 2**-89
    assert row.seed_swap_p == 2**-14 and row.seed_swap_holm_p == 23 * 2**-14
    draws = np.random.default_rng(5000).integers(0, 30, (5000, 30))
    lo, hi = np.quantile((draws < 15).mean(axis=1), [.025, .975])
    assert (row.ci_low, row.ci_high) == pytest.approx((lo, hi))
    ties = table.loc["deadline", "MPPI", "reached"]
    assert ties.mcnemar_p == ties.seed_swap_p == 1


@pytest.mark.parametrize("change", [
    lambda df: df.assign(batch="first"),
    lambda df: df.assign(seed=df.seed + 1),
    lambda df: df[df.seed != 0],
    lambda df: df[df.scenario != "B"],
    lambda df: df[df.algorithm != "MPPI"],
    lambda df: df[df["mode"] == "native"],
    lambda df: pd.concat([df, df.iloc[:1]]),
    lambda df: df.iloc[:-1],
    lambda df: df.assign(timeout=1),
])
def test_blind_rejects_incomplete_mixed_or_corrupt_records(change):
    with pytest.raises(ValueError):
        comparisons(change(synthetic()), SEEDS)


def test_blind_acceptance_unrounded_and_distinct_targets():
    rows = []
    for mode, scope in product(("native", "deadline"), ("all", "CDF", *"ABCDEF")):
        rows.append(dict(batch="blind", algorithm="Lite-Guide", mode=mode, scenario=scope,
                         n={"all": 180, "CDF": 90}.get(scope, 30),
                         reached={"all": 165, "B": 15, "CDF": 89}.get(scope, 30),
                         collision=int(mode == "deadline"), continuous_only=int(mode == "deadline"),
                         episode_mean_ms=3., episode_p95_mean_ms=8., net_loss=3,
                         miss_rate=.01 if scope == "all" else .03))
    data = pd.DataFrame(rows)
    checks = acceptance(data, LIMITS)
    assert checks.target.value_counts().to_dict() == {"required": 17, "zero": 1, "audit": 1}
    assert checks.loc[~checks.passed, "target"].tolist() == ["zero", "audit"]
    data["reached"] -= 1
    data["collision"] += 1
    data["continuous_only"] = 1
    data["net_loss"] = 4
    for metric in ("miss_rate", "episode_mean_ms", "episode_p95_mean_ms"):
        data[metric] = np.nextafter(data[metric], np.inf)
    assert not acceptance(data, LIMITS).passed.any()
    with pytest.raises(ValueError, match="denominators"):
        acceptance(data[data.scenario != "CDF"], LIMITS)
    with pytest.raises(ValueError, match="missing"):
        acceptance(data.assign(episode_mean_ms=np.nan), LIMITS)
