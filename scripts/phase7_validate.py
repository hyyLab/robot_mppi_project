"""Verify the complete, frozen benchmark and replay crossings and near contacts.

Run as python -m scripts.phase7_validate after all six scene blocks finish.
"""

from __future__ import annotations

import argparse
from itertools import product
from math import floor, hypot, isclose
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar

from environment.scenarios import make_scenario
from environment.simulator import Simulator
from evaluation.continuous_collision import (
    continuous_collision_metrics, interpolation_bound, refined_clearance,
)
from evaluation.validation import PRIMARY, clustered_comparisons
from experiments.benchmark import ROOT, planner_config
from experiments.scenarios import ALGORITHM_NAMES, SCENARIO_NAMES
from scripts.phase3_validate import build_planner


def check_grid(frame: pd.DataFrame, seeds: range) -> None:
    expected = set(product(SCENARIO_NAMES, seeds, ALGORITHM_NAMES))
    actual = set(zip(frame.scenario, frame.seed, frame.algorithm))
    if len(frame) != len(expected) or actual != expected:
        raise ValueError("incomplete, unexpected or duplicated benchmark keys")
    events = frame[["reached", "collision", "timeout"]]
    if not (events.isin([0, 1]).all().all() and events.sum(axis=1).eq(1).all()
            and events.idxmax(axis=1).eq(frame.outcome).all()):
        raise ValueError("inconsistent simulator outcomes")


def check_audit(frame: pd.DataFrame) -> None:
    crossed = frame.interframe_crossing.eq(1)
    if not (frame.discrete_collision.eq(frame.collision).all()
            and frame.continuous_collision.eq(frame.continuous_min_clearance_m < 0).all()
            and frame.continuous_collision.eq(crossed | frame.collision.eq(1)).all()
            and frame.continuous_only.eq(crossed & frame.collision.eq(0)).all()
            and frame.continuous_min_clearance_m.le(frame.min_clearance_m).all()
            and frame.continuous_min_time_s.between(0, frame.sim_time_s).all()
            and frame.crossing_time_s.notna().eq(crossed).all()
            and frame.crossing_min_clearance_m.lt(0).eq(crossed).all()):
        raise ValueError("inconsistent continuous collision audit")


def _replay(row, cfg: dict) -> Simulator:
    name, local = planner_config(cfg, row.algorithm)
    planner = build_planner(name, row.seed, local)
    sim = Simulator(row.scenario, robot_params=planner.params, **local["simulation"])
    obs, done, _ = sim.reset(row.seed)
    while not done:
        command, _ = planner.plan(obs)
        obs, done, _ = sim.step(command)
    return sim


def replay_crossing(row, sim: Simulator) -> dict:
    """Recover two executed frames and independently minimize squared distance."""
    start = floor(row.crossing_time_s / sim.dt)
    index = int(row.crossing_obstacle_index)
    evidence = dict(scenario=row.scenario, seed=row.seed, algorithm=row.algorithm,
                    outcome=row.outcome, start_frame=start, dt_s=sim.dt,
                    obstacle_index=index, robot_radius_m=sim.robot_params.radius)
    relative = []
    for i, frame in enumerate(sim.trajectory[start:start + 2]):
        robot, obj = frame.robot, frame.obstacles[index]
        evidence[f"robot_x{i}_m"], evidence[f"robot_y{i}_m"] = robot.x, robot.y
        evidence[f"obs_x{i}_m"], evidence[f"obs_y{i}_m"] = obj.x, obj.y
        relative.append((robot.x - obj.x, robot.y - obj.y))
    evidence["obs_radius_m"] = obj.radius
    radius = sim.robot_params.radius + obj.radius
    (x0, y0), (x1, y1) = relative

    def squared_distance(u):
        return ((1 - u) * x0 + u * x1)**2 + ((1 - u) * y0 + u * y1)**2

    result = minimize_scalar(squared_distance, bounds=(0, 1), method="bounded")
    gap = result.fun**0.5 - radius
    time = (start + result.x) * sim.dt
    if not (result.success and min(hypot(x0, y0), hypot(x1, y1)) >= radius
            and gap < 0 and isclose(gap, row.crossing_min_clearance_m, abs_tol=1e-10)
            and isclose(time, row.crossing_time_s, rel_tol=0, abs_tol=1e-7)):
        raise ValueError("replayed interval disagrees with recorded crossing")
    evidence.update(clearance0_m=hypot(x0, y0) - radius, clearance1_m=hypot(x1, y1) - radius,
                    crossing_time_s=time, crossing_min_clearance_m=gap)
    return evidence


def check_motion_models(new: pd.DataFrame, cfg: dict):
    """Replay every discrete miss and every near contact that could change sign."""
    crossings, sensitivity = [], []
    dt, radius = cfg["simulation"]["dt"], cfg["robot"]["radius"]
    for row in new.itertuples():
        if row.collision and not row.interframe_crossing:
            continue  # A sampled collision is present under both interpretations.
        scene = make_scenario(row.scenario, row.seed, robot_radius=radius)
        bound = interpolation_bound(scene.obstacles, dt, row.sim_time_s)
        if row.continuous_min_clearance_m > bound:
            continue
        sim = _replay(row, cfg)
        frames = sim.trajectory
        audit = continuous_collision_metrics(frames, dt=dt, robot_radius=radius)
        if (len(frames) != row.steps + 1 or
                audit["continuous_min_clearance_m"] != row.continuous_min_clearance_m):
            raise ValueError("replay does not match checkpoint")
        if row.interframe_crossing:
            crossings.append(replay_crossing(row, sim))
        gap = refined_clearance(frames, scene.obstacles, dt, radius)
        sensitivity.append(dict(scenario=row.scenario, seed=row.seed, algorithm=row.algorithm,
                                outcome=row.outcome, interpolation_bound_m=bound,
                                linear_min_clearance_m=row.continuous_min_clearance_m,
                                refined_min_clearance_m=gap, refined_collision=int(gap < 0)))
    return pd.DataFrame(crossings), pd.DataFrame(sensitivity)


def plot_comparison(pairs: pd.DataFrame, output: Path) -> None:
    """Show the two independent batches on the same percentage-point scales."""
    import matplotlib.pyplot as plt

    labels = [name for name in ALGORITHM_NAMES if name != "BARA-full"]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.74, bottom=0.17, wspace=0.13)
    fig.text(0.03, 0.92, "BARA-full compared with six baselines", fontsize=19,
             weight="bold", color="#142c44")
    fig.text(0.03, 0.855, "Paired differences in percentage points   /   95% seed-cluster intervals",
             fontsize=11, color="#41566c")
    for ax, metric, title in zip(axes, PRIMARY, ("Arrival rate", "Discrete collision rate")):
        ax.axvline(0, lw=1.3, color="#607489")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ee")
        ax.set_yticks(y, labels)
        ax.set_ylim(-0.55, len(labels) - 0.45)
        ax.set_title(title, loc="left", pad=12, weight="bold", color="#142c44")
        ax.set_xlabel("Higher favors full" if metric == "reached" else "Lower favors full",
                      labelpad=9, color="#41566c")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors="#213d54")
        for phase, offset, color, marker in [(5, 0.14, "#8699ac", "s"), (7, -0.14, "#007f79", "o")]:
            part = pairs[(pairs.metric == metric) & (pairs.phase == phase)]
            part = part.set_index("baseline").loc[labels]
            ax.hlines(y + offset, part.ci_low * 100, part.ci_high * 100, lw=2.4, color=color)
            ax.scatter(part.difference * 100, y + offset, s=46, marker=marker,
                       color=color, label=f"Phase {phase}", zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper right",
               bbox_to_anchor=(0.987, 0.96), frameon=False, fontsize=11)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def validate(out: Path) -> None:
    previous = ROOT / "results" / "phase5_benchmark"
    snapshot = "benchmark_config_snapshot.yaml"
    cfg = yaml.safe_load((out / snapshot).read_text(encoding="utf-8"))
    if cfg != yaml.safe_load((previous / snapshot).read_text(encoding="utf-8")):
        raise ValueError("benchmark configuration changed since phase 5")
    old = pd.read_csv(previous / "phase5_benchmark_episodes.csv", float_precision="round_trip")
    new = pd.read_csv(out / "phase7_benchmark_episodes.csv", float_precision="round_trip")
    check_grid(old, range(30))
    check_grid(new, range(1000, 1030))
    check_audit(new)
    comparison = []
    for phase, frame in ((5, old), (7, new)):
        pairs = clustered_comparisons(frame)
        if phase == 7:
            saved = pd.read_csv(out / "phase7_benchmark_paired.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(pairs, saved, check_exact=True)
        pooled = pairs.loc[pairs.scenario.eq("all") & pairs.metric.isin(PRIMARY)]
        comparison.append(pooled.assign(phase=phase))

    crossings, sensitivity = check_motion_models(new, cfg)
    tables = {"comparison": pd.concat(comparison, ignore_index=True),
              "crossings": crossings, "sensitivity": sensitivity}
    for kind, table in tables.items():
        name = f"phase7_benchmark_{kind}.csv"
        table.to_csv(out / name, index=False)
        (out.parent / name).write_bytes((out / name).read_bytes())
    figure = out / "phase7_benchmark_comparison.png"
    plot_comparison(tables["comparison"], figure)
    (out.parent / figure.name).write_bytes(figure.read_bytes())
    print(f"Verified {len(new)} independent episodes and {len(crossings)} crossing replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase7_benchmark")
    validate(parser.parse_args().out)
