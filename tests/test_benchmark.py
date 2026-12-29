"""End-to-end checks for the resumable Phase 5 benchmark."""

import subprocess
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation.statistics import wilson_interval
from experiments import benchmark as bench


def short_config():
    cfg = bench.load_config()
    cfg["simulation"]["max_steps"] = 2
    return cfg


def read(out, table):
    return pd.read_csv(out / f"phase5_benchmark_{table}.csv", float_precision="round_trip")


def test_resume_after_interruption_preserves_completed_keys(tmp_path, monkeypatch):
    cfg = short_config()
    run = bench.run_episode
    calls = []

    def interrupt_once(scene, seed, algorithm, config):
        calls.append((scene, seed, algorithm))
        if len(calls) == 2:
            raise InterruptedError
        row = run(scene, seed, algorithm, config)
        row["episode_wall_s"] = 0.12345678901234566
        return row

    monkeypatch.setattr(bench, "run_episode", interrupt_once)
    args = dict(cfg=cfg, seeds=[4], algorithms=["MPPI", "full"], out=tmp_path)
    with pytest.raises(InterruptedError):
        bench.run_benchmark(scenarios=["A"], **args)
    checkpoint = tmp_path / "phase5_benchmark_episodes.csv"
    prefix = checkpoint.read_bytes()
    saved = read(tmp_path, "episodes")
    assert len(saved) == 1 and saved.iloc[0].algorithm == "MPPI"
    bench.run_benchmark(scenarios=["open", "mixed"], **args)
    assert calls[2:] == [("A", 4, "BARA-full"), ("F", 4, "MPPI"), ("F", 4, "BARA-full")]
    episodes = read(tmp_path, "episodes")
    assert len(episodes) == 4
    assert checkpoint.read_bytes().startswith(prefix)
    # A fully completed subset can still rebuild missing reports for ALL scenes.
    (tmp_path / "phase5_benchmark_summary.csv").unlink()
    bench.run_benchmark(scenarios=["F"], **args)
    assert len(calls) == 5
    assert len(read(tmp_path, "summary")) == 4
    assert read(tmp_path, "paired").n.eq(2).all()
    cfg["simulation"]["max_steps"] += 1
    with pytest.raises(ValueError, match="configuration differs"):
        bench.run_benchmark(scenarios=["F"], **args)
    pd.testing.assert_frame_equal(read(tmp_path, "episodes"), episodes, check_exact=True)


def test_summary_pairs_and_only_failed_episodes(tmp_path, monkeypatch):
    cfg = short_config()
    template = bench.run_episode("A", 0, "MPPI", cfg)

    def episode(scene, seed, algorithm, config):
        success = algorithm == "BARA-full" or seed == 0
        collision = not success and seed == 1
        outcome = "reached" if success else "collision" if collision else "timeout"
        return dict(template, scenario=scene, seed=seed, algorithm=algorithm,
                    reached=int(success), collision=int(collision), timeout=int(outcome == "timeout"),
                    outcome=outcome, path_length_m=seed + (1.0 if algorithm == "BARA-full" else 2.0),
                    min_clearance_m=-0.01 if collision else 0.5)

    monkeypatch.setattr(bench, "run_episode", episode)
    bench.run_benchmark(cfg, scenarios=["B"], seeds=[0, 1, 2],
                        algorithms=["MPPI", "BARA-full"], out=tmp_path)
    summary = read(tmp_path, "summary").set_index("algorithm")
    assert set(summary.index) == {"MPPI", "BARA-full"}
    row = summary.loc["MPPI"]
    for rate in ("success_rate", "collision_rate"):
        assert row[rate] == pytest.approx(1 / 3)
        assert row[rate + "_std"] == pytest.approx(np.std([0, 0, 1], ddof=1))
        assert (row[rate + "_ci_low"], row[rate + "_ci_high"]) == pytest.approx(wilson_interval(1, 3))
    assert row.path_length_m_mean == 3 and row.path_length_m_std == 1
    assert row.path_length_m_ci_low < 3 < row.path_length_m_ci_high
    for metric in ("delta_v_mean", "delta_w_mean", "control_acceleration_mean",
                   "planning_time_mean_ms", "planning_time_p95_ms", "risk_evaluations"):
        assert all(f"{metric}_{key}" in summary for key in ("mean", "std", "ci_low", "ci_high"))

    pairs = read(tmp_path, "paired").set_index("metric")
    assert set(pairs.index) == {"reached", "collision", "path_length_m", "task_completion_time_s",
                                "min_clearance_m", "planning_time_mean_ms"}
    assert pairs.n.eq(3).all() and pairs.scenario.eq("all").all()
    assert pairs.baseline.eq("MPPI").all() and pairs.algorithm.eq("BARA-full").all()
    assert pairs.multiple_comparison_correction.eq("none").all()
    assert {"wilcoxon_statistic", "p_value", "difference", "ci_low", "ci_high"} <= set(pairs)
    assert pairs.loc["reached", "difference"] == pytest.approx(2 / 3)
    assert pairs.loc["collision", "difference"] == pytest.approx(-1 / 3)
    assert pairs.loc["path_length_m", ["difference", "ci_low", "ci_high"]].eq(-1).all()
    assert pd.isna(pairs.loc["task_completion_time_s", "p_value"])

    failures = read(tmp_path, "failures")
    assert list(failures.columns) == [
        "scenario", "seed", "algorithm", "outcome", "steps", "path_length_m",
        "min_clearance_m", "mean_predicted_probability", "planning_time_mean_ms",
    ]
    assert list(failures[["scenario", "seed", "algorithm", "outcome"]].itertuples(
        index=False, name=None)) == [("B", 1, "MPPI", "collision"), ("B", 2, "MPPI", "timeout")]
    assert failures.min_clearance_m.tolist() == [-0.01, 0.5]


def test_cli_two_scenarios_two_seeds_all_planners(tmp_path):
    out = tmp_path / "phase5_benchmark"
    cfg = tmp_path / "short.yaml"
    cfg.write_text("simulation:\n  max_steps: 2\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "experiments.benchmark", "--all", "--seeds", "2",
         "--scenarios", "A", "F", "--config", str(cfg), "--out", str(out)],
        cwd=bench.ROOT, check=True, timeout=90,
    )
    episodes = read(out, "episodes")
    expected = set(product("AF", range(2), bench.ALGORITHM_NAMES))
    assert len(episodes) == len(expected) == 28
    assert set(zip(episodes.scenario, episodes.seed, episodes.algorithm)) == expected
    assert episodes.steps.eq(2).all() and episodes.outcome.eq("timeout").all()
    assert len(read(out, "summary")) == 14
    assert len(read(out, "failures")) == 28
    pairs = read(out, "paired")
    assert pairs.n.eq(4).all() and len(pairs) == 66
    full = pairs[pairs.algorithm == "BARA-full"]
    assert set(full.baseline) == set(bench.ALGORITHM_NAMES) - {"BARA-full"}
    assert full.groupby("baseline").metric.nunique().eq(6).all()
    assert (out / "phase5_benchmark.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    snapshot = yaml.safe_load((out / "benchmark_config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot == bench.load_config(cfg)
    assert snapshot["simulation"]["max_steps"] == 2
    assert episodes.config_horizon.eq(snapshot["mppi"]["horizon"]).all()
    for path in out.glob("phase5_benchmark*"):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()
