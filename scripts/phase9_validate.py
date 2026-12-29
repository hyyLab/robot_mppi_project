"""Small paired native and 8 ms pilot. Development seeds only.

python -m scripts.phase9_validate --out results/phase9_pilot
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from environment.robot import RobotParams
from environment.simulator import Simulator
from evaluation.continuous_collision import continuous_collision_metrics
from experiments.benchmark import ROOT, _write_rows, load_config, run_episode
from experiments.scenarios import SCENARIO_NAMES

ALGORITHMS = ("BARA-full", "BARA-Lite", "DRPA-Risk64", "DRPAMPPI")
SEEDS = (0, 1, 2)
MODES = {"native": None, "deadline": 8.0}
ORDER_STREAM = 9


def block_order(scene, seed):
    options = list(product(ALGORITHMS, MODES))
    rng = np.random.default_rng([ORDER_STREAM, SCENARIO_NAMES.index(scene), seed])
    return [options[i] for i in rng.permutation(len(options))]


def summarize(episodes, actions):
    """Pool steps only for explicit step statistics. Runs stop at episode boundaries."""
    rows = []
    for cols in (["mode", "algorithm", "scenario"], ["mode", "algorithm"]):
        traces = actions.groupby(cols)
        for key, group in episodes.groupby(cols):
            mode, algorithm, *scene = key
            times = traces.get_group(key).planning_ms
            rows.append(dict(
                mode=mode, algorithm=algorithm, scenario=scene[0] if scene else "all",
                n=len(group), steps=len(times),
                **group[["reached", "collision", "timeout", "continuous_collision"]].sum().to_dict(),
                episode_mean_ms=group.planning_time_mean_ms.mean(),
                episode_p95_mean_ms=group.planning_time_p95_ms.mean(),
                step_mean_ms=times.mean(), step_p95_ms=times.quantile(.95), step_max_ms=times.max(),
                miss_rate=(times > MODES[mode]).mean() if mode == "deadline" else None,
                longest_brake_run=group.longest_brake_run.max(),
            ))
    return pd.DataFrame(rows)


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("pilot requires an empty output directory")
    cfg = load_config()
    snapshot = dict(config=cfg, algorithms=list(ALGORITHMS), scenarios=list(SCENARIO_NAMES),
                    seeds=list(SEEDS), deadlines_ms=MODES, order_stream=ORDER_STREAM)
    snapshot["variants"] = {
        "BARA-Lite": dict(mc_checkpoints=[128], velocity_envelope=True, shared_worlds=True,
                          escape_enabled=True, adaptive_exploration=True),
        "DRPA-Risk64": dict(mc_samples=64, escape_enabled=True, adaptive_exploration=False),
        "BARA-full": dict(escape_enabled=True, adaptive_exploration=True),
        "DRPAMPPI": dict(escape_enabled=True, adaptive_exploration=False),
    }
    (out / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    episodes = []
    for scene, seed in product(SCENARIO_NAMES, SEEDS):
        for pos, (algorithm, mode) in enumerate(block_order(scene, seed), start=1):
            deadline = MODES[mode]
            row = run_episode(scene, seed, algorithm, cfg, deadline_ms=deadline, trace=True)
            # Only the two BARA evaluators expose their internal risk timers.
            if algorithm in ("DRPA-Risk64", "DRPAMPPI"):
                for key in ("risk_time_mean_ms", "risk_time_p95_ms", "risk_time_max_ms"):
                    row[key] = None
                row["risk_samples_per_update_mean"] = 64 if algorithm == "DRPA-Risk64" else 0
            trace = pd.DataFrame(row.pop("actions"))
            late = trace.planning_ms.gt(deadline) if deadline is not None else np.zeros(len(trace), bool)
            if (len(trace) != row["steps"] or not np.isfinite(trace.planning_ms).all()
                    or not np.array_equal(trace.step, np.arange(1, row["steps"] + 1))
                    or not np.array_equal(trace.source, np.where(late, "brake", "plan"))
                    or int(late.sum()) != row.get("deadline_misses", 0)):
                raise ValueError(f"inconsistent trace for {scene} {seed} {algorithm} {mode}")
            brake = trace.source.eq("brake")
            longest = int(brake.groupby((~brake).cumsum()).sum().max())
            row.update(mode=mode, order_position=pos, longest_brake_run=longest)
            trace = trace.assign(scenario=scene, seed=seed, algorithm=algorithm, mode=mode)
            trace.to_csv(out / "actions.csv.gz", mode="a", header=not episodes, index=False)
            episodes.append(row)
            _write_rows(out / "episodes.csv", episodes)
        print(scene, seed, len(episodes), "episodes", flush=True)
    actions = pd.read_csv(out / "actions.csv.gz", float_precision="round_trip")
    summary = summarize(pd.DataFrame(episodes), actions)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def audit(out):
    """Replay the stored decisions, including the actuator limits on braking."""
    out = Path(out)
    cfg = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))["config"]
    episodes = pd.read_csv(out / "episodes.csv", float_precision="round_trip")
    actions = pd.read_csv(out / "actions.csv.gz", float_precision="round_trip")
    keys = ["scenario", "seed", "algorithm", "mode"]
    expected = [(sc, seed, alg, mode) for sc, seed in product(SCENARIO_NAMES, SEEDS)
                for alg, mode in block_order(sc, seed)]
    if (list(episodes[keys].itertuples(index=False, name=None)) != expected
            or episodes.steps.sum() != len(actions)):
        raise ValueError("incomplete pilot schedule")
    traces = actions.groupby(keys)
    for row in episodes.itertuples():
        key = row.scenario, row.seed, row.algorithm, row.mode
        trace = traces.get_group(key)
        deadline = MODES[row.mode]
        late = (trace.planning_ms > deadline) if deadline is not None else pd.Series(False, index=trace.index)
        if (not np.array_equal(trace.step, np.arange(1, row.steps + 1))
                or not np.array_equal(trace.source, np.where(late, "brake", "plan"))
                or (deadline is not None and late.sum() != row.deadline_misses)
                or late.groupby((~late).cumsum()).sum().max() != row.longest_brake_run
                or trace.risk_evaluations.sum() != row.risk_evaluations):
            raise ValueError(f"invalid action trace {key}")
        np.testing.assert_allclose(
            [trace.planning_ms.mean(), trace.planning_ms.quantile(.95), trace.planning_ms.max()],
            [row.planning_time_mean_ms, row.planning_time_p95_ms, row.planning_time_max_ms])
        sim = Simulator(row.scenario, robot_params=RobotParams(**cfg["robot"]), **cfg["simulation"])
        sim.reset(row.seed)
        for step in trace.itertuples():
            command = (0., 0.) if step.source == "brake" else (step.planned_v, step.planned_w)
            obs, done, info = sim.step(command)
            if (done != (step.step == row.steps)
                    or (obs.robot.v, obs.robot.w) != (step.executed_v, step.executed_w)):
                raise ValueError(f"replay mismatch {key} at {step.step}")
        audit_result = continuous_collision_metrics(
            sim.trajectory, dt=sim.dt, robot_radius=sim.robot_params.radius)
        if (not info[row.outcome] or not getattr(row, row.outcome)
                or audit_result["continuous_collision"] != row.continuous_collision
                or abs(audit_result["continuous_min_clearance_m"] - row.continuous_min_clearance_m) > 1e-11):
            raise ValueError(f"outcome mismatch {key}")
    pd.testing.assert_frame_equal(pd.read_csv(out / "summary.csv"), summarize(episodes, actions),
                                  check_dtype=False, atol=1e-11)
    print(f"Replayed {len(episodes)} episodes and {len(actions)} steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase9_pilot")
    parser.add_argument("--audit", action="store_true", help="verify existing logs without replanning")
    args = parser.parse_args()
    if args.audit:
        audit(args.out)
    else:
        run(args.out)
