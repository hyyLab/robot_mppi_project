"""Audit the phase-eight traces and compare the complete batch with phase five.

python -m scripts.phase8_analyze [--out results/phase8_deadline]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from environment.robot import RobotParams
from environment.simulator import Simulator
from evaluation.statistics import bootstrap_ci
from experiments.benchmark import ROOT
from experiments.deadline import OUT, algorithm_order
from experiments.scenarios import ALGORITHM_NAMES, SCENARIO_NAMES

KEY = ["scenario", "seed", "algorithm"]
EVENTS = ["reached", "collision", "timeout"]
NATIVE = ROOT / "results" / "phase5_benchmark"


def pair_episodes(episodes, native):
    """Keep seed-level pairs, rejecting either missing or extra episodes."""
    metrics = ["outcome", *EVENTS, "steps", "path_length_m", "min_clearance_m",
               "planning_time_mean_ms", "planning_time_p95_ms", "planning_time_max_ms"]
    for table in (episodes, native):
        flags = table[EVENTS]
        if (table[KEY].isna().any().any() or not flags.isin([0, 1]).all().all()
                or not flags.sum(axis=1).eq(1).all()
                or not flags.idxmax(axis=1).eq(table.outcome).all()):
            raise ValueError("invalid episode key or outcome")
    pairs = episodes.merge(native[KEY + metrics], on=KEY, how="outer", validate="one_to_one",
                           indicator=True, suffixes=("", "_native"))
    if not pairs.pop("_merge").eq("both").all():
        raise ValueError("missing native or deadline episode")
    for col in metrics[1:]:
        pairs[col + "_delta"] = pairs[col] - pairs[col + "_native"]
    return pairs


def audit_trace(episodes, actions, cfg, deadline_ms):
    """Replay recorded decisions, including simulator acceleration limits."""
    groups = actions.groupby(KEY, sort=False)
    if len(groups) != len(episodes) or not episodes.deadline_ms.eq(deadline_ms).all():
        raise ValueError("inconsistent action blocks or budget")
    for row in episodes.itertuples():
        key = row.scenario, row.seed, row.algorithm
        a = groups.get_group(key)
        t = a.planning_ms
        late = t > deadline_ms
        if (not np.array_equal(a.step, np.arange(1, row.steps + 1))
                or not np.isfinite(t).all() or t.lt(0).any()
                or not np.array_equal(a.source, np.where(late, "brake", "plan"))
                or not late.sum() == row.brake_actions == row.deadline_misses
                or row.plan_actions != row.steps - row.brake_actions
                or not np.isclose(row.miss_rate, late.mean())
                or not np.allclose([t.mean(), t.quantile(.95), t.max()],
                                   [row.planning_time_mean_ms, row.planning_time_p95_ms,
                                    row.planning_time_max_ms])):
            raise ValueError(f"inconsistent timing or action counts for {key}")
        sim = Simulator(row.scenario, robot_params=RobotParams(**cfg["robot"]), **cfg["simulation"])
        obs, done, info = sim.reset(row.seed)
        for step in a.itertuples():
            # With symmetric acceleration bounds a zero target is equivalent
            # to phase four's one-step braking. This checks it independently.
            command = (0., 0.) if step.source == "brake" else (step.planned_v, step.planned_w)
            obs, done, info = sim.step(command)
            if ((obs.robot.v, obs.robot.w) != (step.executed_v, step.executed_w)
                    or done != (step.step == row.steps)):
                raise ValueError(f"replay mismatch for {key} at step {step.step}")
        if not info[row.outcome]:
            raise ValueError(f"outcome mismatch for {key}")


def load_batch(out):
    settings = yaml.safe_load((out / "deadline_config.yaml").read_text(encoding="utf-8"))
    original = yaml.safe_load((NATIVE / "benchmark_config_snapshot.yaml").read_text(encoding="utf-8"))
    if settings["config"] != original:
        raise ValueError("planner or simulation settings differ from phase five")
    tables, traces = [], []
    for scene in SCENARIO_NAMES:
        episodes = pd.read_csv(out / f"episodes_{scene}.csv", float_precision="round_trip")
        trace = out / f"actions_{scene}.csv.gz"
        orders = [algorithm_order(scene, seed) for seed in range(30)]
        expected = [(scene, seed, alg, pos, "|".join(order))
                    for seed, order in enumerate(orders) for pos, alg in enumerate(order, 1)]
        columns = KEY + ["order_position", "run_order"]
        if (list(episodes[columns].itertuples(index=False, name=None)) != expected
                or episodes.trace_end.iloc[-1] != trace.stat().st_size):
            raise ValueError(f"incomplete or out-of-order checkpoint for {scene}")
        actions = pd.read_csv(trace, float_precision="round_trip")
        audit_trace(episodes, actions, original, settings["deadline_ms"])
        tables.append(episodes)
        traces.append(actions)
    native = pd.read_csv(NATIVE / "phase5_benchmark_episodes.csv", float_precision="round_trip")
    return pair_episodes(pd.concat(tables, ignore_index=True), native), pd.concat(traces, ignore_index=True)


def summarize(pairs, actions):
    """Use pooled steps for timing and misses, paired seed blocks for outcome CIs."""
    summary, paired = [], []
    for cols in (["scenario", "algorithm"], "algorithm"):
        traces = actions.groupby(cols)
        for key, group in pairs.groupby(cols):
            scene, algorithm = key if isinstance(key, tuple) else ("all", key)
            t = traces.get_group(key).planning_ms
            common = dict(scenario=scene, algorithm=algorithm, episodes=len(group),
                          seeds=group.seed.nunique(), deadline_ms=group.deadline_ms.iloc[0])
            counts = group[[*EVENTS, "steps", "deadline_misses", "plan_actions",
                            "brake_actions", "continuous_only"]].sum().to_dict()
            summary.append(dict(
                **common, **counts, miss_rate=counts["deadline_misses"] / counts["steps"],
                plan_rate=counts["plan_actions"] / counts["steps"],
                episode_miss_rate_mean=group.miss_rate.mean(),
                brake_actions_mean=group.brake_actions.mean(),
                episodes_with_misses=group.deadline_misses.gt(0).sum(),
                planning_time_mean_ms=t.mean(), planning_time_p95_ms=t.quantile(.95),
                planning_time_max_ms=t.max(), calls_over_50ms=t.gt(50).sum(),
                episode_p95_mean_ms=group.planning_time_p95_ms.mean(),
                episodes_p95_over_50ms=group.planning_time_p95_ms.gt(50).sum(),
                **{f"{event}_rate": group[event].mean() for event in EVENTS},
            ))
            comparison = common.copy()
            for event in EVENTS:
                diff = group[event + "_delta"]
                low, high = bootstrap_ci(diff.groupby(group.seed).mean())
                comparison.update({
                    event: counts[event], event + "_native": group[event + "_native"].sum(),
                    event + "_deadline_only": diff.gt(0).sum(),
                    event + "_native_only": diff.lt(0).sum(),
                    event + "_rate_delta": diff.mean(),
                    event + "_ci_low": low, event + "_ci_high": high,
                })
            comparison["steps_delta_mean"] = group.steps_delta.mean()
            comparison["episode_p95_delta_mean_ms"] = group.planning_time_p95_ms_delta.mean()
            paired.append(comparison)
    return pd.DataFrame(summary), pd.DataFrame(paired)


def plot_summary(summary, paired, path):
    import matplotlib.pyplot as plt

    def matrix(frame, col):
        return frame.pivot(index="algorithm", columns="scenario", values=col).loc[
            list(ALGORITHM_NAMES), list(SCENARIO_NAMES)].to_numpy()

    n = int(summary.loc[summary.scenario != "all", "episodes"].iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.7), layout="constrained")
    fig.suptitle(f"Phase 8   /   {summary.deadline_ms.iloc[0]:g} ms planning deadline",
                 fontsize=17, fontweight="bold", color="#18364b")
    panels = [
        ("Arrivals per " + str(n) + " episodes", matrix(summary, "reached"), "GnBu", 0, n, "d"),
        ("Arrivals lost vs. native (paired)", matrix(paired, "reached_native_only"),
         "Oranges", 0, n, "d"),
        ("Braking substitutions (% of steps)", 100 * matrix(summary, "miss_rate"),
         "YlOrRd", 0, 100, ".2f"),
        ("Mean episode P95 (ms)", matrix(summary, "episode_p95_mean_ms"),
         "BuPu", 0, summary.episode_p95_mean_ms.max(), ".2f"),
    ]
    for ax, (title, values, cmap, lo, hi, fmt) in zip(axes.flat, panels):
        image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=lo, vmax=hi)
        ax.set_title(title, loc="left", fontweight="bold", pad=12, color="#18364b")
        ax.set_xticks(range(len(SCENARIO_NAMES)), SCENARIO_NAMES)
        ax.set_yticks(range(len(ALGORITHM_NAMES)), ALGORITHM_NAMES)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(values):
            rgb = image.cmap(image.norm(value))[:3]
            dark = np.dot(rgb, [.299, .587, .114]) < .52
            ax.text(j, i, format(value, fmt), ha="center", va="center",
                    color="white" if dark else "#102f44", fontsize=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def analyze(out=OUT):
    out = Path(out)
    pairs, actions = load_batch(out)
    summary, paired = summarize(pairs, actions)
    # A custom run keeps its exports local and cannot replace the main tables.
    dest = out.parent if out.resolve() == OUT.resolve() else out
    prefix = dest / "phase8_deadline"
    first = KEY + ["order_position", "run_order"]
    remaining = [c for c in pairs if c not in first and c != "trace_end"]
    episodes = pairs[first + remaining]
    for name, frame in (("episodes", episodes), ("summary", summary), ("paired", paired),
                        ("failures", episodes[episodes.outcome != "reached"])):
        frame.to_csv(f"{prefix}_{name}.csv", index=False)
    plot_summary(summary, paired, f"{prefix}.png")
    print(f"Verified {len(pairs)} pairs and {len(actions)} steps. Wrote {prefix} tables and plot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="directory with all six completed scenes")
    analyze(parser.parse_args().out)
