"""Check paired comparisons, denominators, replay and the committed phase-eight batch."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import run_episode, load_config
from experiments.deadline import OUT, algorithm_order
from experiments.scenarios import ALGORITHM_NAMES, SCENARIO_NAMES
from scripts.phase8_analyze import KEY, EVENTS, NATIVE, audit_trace, pair_episodes, summarize


def test_timing_is_step_weighted_and_outcomes_are_seed_paired():
    def episode(seed, reached, steps, misses):
        return dict(scenario="C", algorithm="MPPI", seed=seed, deadline_ms=8,
                    outcome="reached" if reached else "timeout", reached=reached,
                    collision=0, timeout=1 - reached, steps=steps, deadline_misses=misses,
                    brake_actions=misses, plan_actions=steps - misses, continuous_only=0,
                    miss_rate=misses / steps, path_length_m=0., min_clearance_m=.2,
                    planning_time_mean_ms=2., planning_time_p95_ms=9., planning_time_max_ms=10.)

    runs = pd.DataFrame([episode(1, 1, 1, 1), episode(2, 0, 3, 0)])
    native = pd.DataFrame([episode(2, 1, 3, 0), episode(1, 0, 1, 0)])
    trace = pd.DataFrame(dict(scenario="C", algorithm="MPPI", planning_ms=[10., 2., 2., 2.]))
    pairs = pair_episodes(runs, native)
    summary, paired = summarize(pairs, trace)
    assert summary.miss_rate.eq(.25).all() and summary.episode_miss_rate_mean.eq(.5).all()
    assert summary.planning_time_mean_ms.eq(4.).all()
    assert np.allclose(summary.planning_time_p95_ms, 8.8)
    assert paired.reached_rate_delta.eq(0).all()
    assert paired.reached_deadline_only.eq(1).all() and paired.reached_native_only.eq(1).all()
    with pytest.raises(ValueError, match="missing"):
        pair_episodes(runs, native.iloc[:1])
    with pytest.raises(pd.errors.MergeError):
        pair_episodes(pd.concat([runs, runs]), native)


def test_audit_checks_source_and_executed_command():
    cfg = load_config()
    cfg["simulation"]["max_steps"] = 3
    row = run_episode("A", 0, "MPPI", cfg, deadline_ms=8)
    a = pd.DataFrame(row.pop("actions")).assign(**{key: row[key] for key in KEY})
    frame = pd.DataFrame([row])
    audit_trace(frame, a, cfg, 8)
    with pytest.raises(ValueError, match="timing or action"):
        audit_trace(frame, a.assign(source="unknown"), cfg, 8)
    with pytest.raises(ValueError, match="replay"):
        audit_trace(frame, a.assign(executed_w=99.), cfg, 8)


def test_phase8_exports_match_native_and_saved_steps():
    def table(name):
        return pd.read_csv(OUT.parent / f"phase8_deadline_{name}.csv", float_precision="round_trip")

    episodes, summary, paired = map(table, ("episodes", "summary", "paired"))
    assert len(episodes) == 1260 and len(summary) == len(paired) == 49
    assert set(episodes[KEY].itertuples(index=False, name=None)) == set(
        product(SCENARIO_NAMES, range(30), ALGORITHM_NAMES))
    assert episodes.deadline_ms.eq(8).all()
    assert episodes.deadline_misses.eq(episodes.brake_actions).all()
    assert (episodes.plan_actions + episodes.brake_actions).equals(episodes.steps)
    assert episodes[EVENTS].sum(axis=1).eq(1).all()
    assert episodes.miss_rate.eq(episodes.deadline_misses / episodes.steps).all()
    assert table("failures")[KEY].equals(episodes[episodes.outcome != "reached"][KEY].reset_index(drop=True))
    native = pd.read_csv(NATIVE / "phase5_benchmark_episodes.csv").set_index(KEY).sort_index()
    assert episodes.set_index(KEY).sort_index().outcome_native.equals(native.outcome)
    for (scene, seed), block in episodes.groupby(["scenario", "seed"]):
        order = algorithm_order(scene, seed)
        assert tuple(block.sort_values("order_position").algorithm) == order
        assert block.run_order.eq("|".join(order)).all()
    for scene in SCENARIO_NAMES:
        steps = pd.read_csv(OUT / f"actions_{scene}.csv.gz", float_precision="round_trip")
        assert steps.source.eq("brake").equals(steps.planning_ms.gt(8))
        assert steps.source.isin(["brake", "plan"]).all()
        g = steps.groupby(KEY)
        rows = episodes[episodes.scenario == scene].set_index(KEY).sort_index()
        assert g.size().equals(rows.steps)
        assert g.planning_ms.max().equals(rows.planning_time_max_ms)
        timing = steps.groupby("algorithm").planning_ms
        saved = summary[summary.scenario == scene].set_index("algorithm").sort_index()
        assert np.allclose(timing.mean(), saved.planning_time_mean_ms)
        assert np.allclose(timing.quantile(.95), saved.planning_time_p95_ms)
    for row in paired.itertuples():
        block = episodes[episodes.algorithm == row.algorithm]
        if row.scenario != "all":
            block = block[block.scenario == row.scenario]
        assert row.episodes == len(block) and row.seeds == 30
        assert row.reached_deadline_only == block.reached_delta.gt(0).sum()
        assert row.reached_native_only == block.reached_delta.lt(0).sum()
        assert row.reached_rate_delta == pytest.approx(block.reached_delta.mean())
    assert (OUT.parent / "phase8_deadline.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
