"""Phase 9.4 development ablation. Serial, resumable by episode within each scene."""

import argparse
import gzip
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from environment.robot import RobotParams
from environment.simulator import Simulator
from evaluation.continuous_collision import continuous_collision_metrics
from evaluation.phase9_ablation import comparisons, summarize
from experiments.benchmark import ROOT, _read_rows, _write_rows, load_config, run_episode
from experiments.scenarios import SCENARIO_NAMES, LITE_DISABLED, NARROW_VARIANTS
from scripts.phase9_narrow import MODES, PassageTrace

OUT = ROOT / "results" / "phase9_ablation"
PLAN = ROOT / "docs" / "PHASE9_ABLATION_PLAN.md"
ALGORITHMS = (
    "MPPI", "RiskMPPI", "DRPAMPPI", "BARA-full", "DRPA-Risk64", "BARA-Lite",
    "Lite-Guide", "BARA-Narrow", "Lite-Barrier", "Lite-NoRisk", "Lite-NoExplore",
    "Lite-NoEscape",
)
PAIRS = [
    ["Lite-Guide", "BARA-Lite"],
    ["Lite-Barrier", "BARA-Lite"],
    ["BARA-Narrow", "Lite-Guide"],
    ["BARA-Narrow", "Lite-Barrier"],
    ["BARA-Lite", "Lite-NoRisk"],
    ["BARA-Lite", "Lite-NoExplore"],
    ["BARA-Lite", "Lite-NoEscape"],
    ["BARA-Lite", "BARA-full"],
    ["DRPA-Risk64", "DRPAMPPI"],
    ["DRPAMPPI", "MPPI"],
    ["RiskMPPI", "MPPI"],
    ["Lite-Guide", "DRPA-Risk64"],
    ["BARA-Narrow", "DRPA-Risk64"],
]
SEEDS = tuple(range(10))
KEY = ["scenario", "seed", "algorithm", "mode"]


def schedule(scene):
    arms = list(product(ALGORITHMS, MODES))
    for seed in SEEDS:
        order = np.random.default_rng([94, SCENARIO_NAMES.index(scene), seed]).permutation(len(arms))
        for pos, index in enumerate(order, 1):
            yield (scene, seed, *arms[index]), pos


def design(cfg):
    plan = PLAN.read_text(encoding="utf-8")
    names = re.findall(r"^\d+\. ([\w-]+)", plan, re.M)
    pairs = re.findall(r"^\| ([\w-]+) \| ([\w-]+) \|", plan, re.M)[1:]
    if tuple(names) != ALGORITHMS or list(map(list, pairs)) != PAIRS:
        raise ValueError("code differs from preregistered comparisons")
    return dict(config=cfg, algorithms=list(ALGORITHMS), pairs=PAIRS, seeds=list(SEEDS),
                scenarios=list(SCENARIO_NAMES), modes=MODES, order_stream=94,
                lite_disabled=LITE_DISABLED, narrow_variants=NARROW_VARIANTS,
                bootstrap_draws=5000, bootstrap_seed=5000, preregistration=plan)


def check_prefix(rows, scene, path, *, resume=False, expected=None):
    if expected is None:
        expected = list(schedule(scene))
    end = 0
    for i, row in enumerate(rows):
        if (i >= len(expected) or (tuple(row[k] for k in KEY), row["order_position"]) != expected[i]
                or row["trace_end"] <= end):
            raise ValueError(f"bad checkpoint {scene} row {i}")
        end = int(row["trace_end"])
    size = path.stat().st_size if path.exists() else 0
    if size < end:
        raise ValueError("missing committed actions")
    if not resume and (size != end or len(rows) != len(expected)):
        raise ValueError(f"incomplete scene {scene}")
    if size > end:
        # Each completed row commits a whole gzip member. Drop only an uncommitted tail.
        with path.open("r+b") as stream:
            stream.truncate(end)


def run(out, scenes=SCENARIO_NAMES):
    cfg = load_config()
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "config.yaml"
    settings = design(cfg)
    if snapshot.exists():
        if yaml.safe_load(snapshot.read_text(encoding="utf-8")) != settings:
            raise ValueError("configuration differs from checkpoint")
    else:
        if any(out.iterdir()):
            raise ValueError("new run requires an empty directory")
        snapshot.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False),
                            encoding="utf-8")
    for scene in scenes:
        run_scene(out, scene, cfg, list(schedule(scene)), len(ALGORITHMS) * len(MODES))


def run_scene(out, scene, cfg, expected, block_size):
    """Write one serial block, committing the gzip offset with each episode."""
    checkpoint = out / f"episodes_{scene}.csv"
    path = out / f"actions_{scene}.csv.gz"
    rows = _read_rows(checkpoint)
    # Before the first full row pandas may infer the Lite checkpoint as float.
    for row in rows:
        if row["config_mc_checkpoints"] == 128:
            row["config_mc_checkpoints"] = "128"
    check_prefix(rows, scene, path, resume=True, expected=expected)
    for key, pos in expected[len(rows):]:
        _, seed, name, mode = key
        log = PassageTrace()
        row = run_episode(scene, seed, name, cfg, deadline_ms=MODES[mode],
                          trace=True, on_step=log.record)
        extra, counts = log.finish(cfg)
        actions = pd.concat([pd.DataFrame(row.pop("actions")), extra], axis=1)
        if len(actions) != row["steps"] or actions.step.isna().any():
            raise ValueError(f"trace length mismatch {key}")
        if not row["config_mc_checkpoints"]:
            for statistic in ("mean", "p95", "max"):
                row[f"risk_time_{statistic}_ms"] = None
            row["risk_samples_per_update_mean"] = 64 if name in ("RiskMPPI", "DRPA-Risk64") else 0
        with gzip.open(path, "at", newline="", encoding="utf-8", compresslevel=4) as stream:
            actions.assign(**dict(zip(KEY, key))).to_csv(stream, header=not rows, index=False)
        row.update(mode=mode, order_position=pos, trace_end=path.stat().st_size, **counts)
        rows.append(row)
        _write_rows(checkpoint, rows)
        if pos == block_size:
            print(scene, seed, len(rows), "committed", flush=True)
    check_prefix(rows, scene, path, expected=expected)
    print(scene, "complete", len(rows), sum(r["steps"] for r in rows), "steps", flush=True)


def audit_scene(out, scene, cfg, *, expected=None):
    """Audit recorded times and executed motion without altering the original decisions."""
    rows = _read_rows(out / f"episodes_{scene}.csv")
    path = out / f"actions_{scene}.csv.gz"
    check_prefix(rows, scene, path, expected=expected)
    actions = pd.read_csv(path, float_precision="round_trip")
    if len(actions) != sum(r["steps"] for r in rows):
        raise ValueError("wrong action count")
    groups = actions.groupby(KEY)
    for row in rows:
        key = tuple(row[k] for k in KEY)
        tr = groups.get_group(key).reset_index(drop=True)
        deadline = MODES[row["mode"]]
        late = tr.planning_ms.gt(deadline) if deadline else pd.Series(False, index=tr.index)
        if (row["deadline_ms"] != deadline
                or (deadline and (row["brake_actions"] != late.sum()
                                  or row["plan_actions"] != len(tr) - late.sum()))
                or not np.array_equal(tr.step, np.arange(1, row["steps"] + 1))
                or not np.isfinite(tr.planning_ms).all() or tr.planning_ms.lt(0).any()
                or not np.array_equal(tr.source, np.where(late, "brake", "plan"))
                or (deadline and late.sum() != row["deadline_misses"])
                or tr.risk_evaluations.sum() != row["risk_evaluations"]):
            raise ValueError(f"invalid actions {key}")
        np.testing.assert_allclose(
            [tr.planning_ms.mean(), tr.planning_ms.quantile(.95), tr.planning_ms.max()],
            [row[f"planning_time_{s}_ms"] for s in ("mean", "p95", "max")])
        if row["algorithm"] in NARROW_VARIANTS:
            switches = NARROW_VARIANTS[row["algorithm"]]
            guiding = tr.guide.isin(["entry", "center", "exit"])
            tracking = tr.tracked_stage.isin(["entry", "center", "exit"])
            if (not np.array_equal(guiding, tracking & switches["narrow_guidance"])
                    or (tr.relaxed_samples.gt(0) & ~(tracking & switches["narrow_barrier"])).any()
                    or not tr.loc[tracking, "route_gap_m"].ge(.025).all()):
                raise ValueError(f"inconsistent passage switches {key}")
        sim = Simulator(scene, robot_params=RobotParams(**cfg["robot"]), **cfg["simulation"])
        sim.reset(row["seed"])
        for step in tr.itertuples():
            command = (0., 0.) if step.source == "brake" else (step.planned_v, step.planned_w)
            obs, done, info = sim.step(command)
            robot = obs.robot
            if (done != (step.step == row["steps"]) or
                    (robot.x, robot.y, robot.v, robot.w) !=
                    (step.x, step.y, step.executed_v, step.executed_w)):
                raise ValueError(f"execution mismatch {key} step {step.step}")
        actual = continuous_collision_metrics(sim.trajectory, dt=sim.dt,
                                              robot_radius=sim.robot_params.radius)
        if (not info[row["outcome"]] or any(row[k] != v for k, v in info.items())
                or any(row[k] != actual[k] for k in ("continuous_collision", "continuous_only",
                                                     "interframe_crossing", "discrete_collision"))):
            raise ValueError(f"outcome mismatch {key}")
        np.testing.assert_allclose([tr.continuous_gap_m.min(), row["continuous_min_clearance_m"]],
                                   actual["continuous_min_clearance_m"], rtol=0, atol=1e-11)
        # Recompute passage labels independently of which target the planner chose.
        log = PassageTrace()
        log.frames = sim.trajectory
        log.rows = tr[["guide", "event", "relaxed_samples"]].assign(
            crossing="none", gate=np.nan, offset_m=np.nan).to_dict("records")
        extra, counts = log.finish(cfg)
        if any(row[k] != v for k, v in counts.items()):
            raise ValueError(f"guidance counts mismatch {key}")
        pd.testing.assert_frame_equal(extra, tr[extra.columns], check_dtype=False, atol=1e-11)
    print("Audited", scene, len(rows), len(actions), flush=True)
    return pd.DataFrame(rows)


def analyze(out):
    cfg = load_config()
    if yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8")) != design(cfg):
        raise ValueError("configuration differs from checkpoint")
    episodes = pd.concat([audit_scene(out, sc, cfg) for sc in SCENARIO_NAMES], ignore_index=True)
    table = summarize(episodes)
    contrasts = comparisons(episodes, PAIRS)
    save_tables(out, episodes, table, contrasts)


def save_tables(out, episodes, table, contrasts):
    """Publish derived CSVs once, checking existing results on a repeat audit."""
    for name, data in [("episodes", episodes), ("summary", table), ("comparisons", contrasts),
                       ("failures", episodes[episodes.outcome != "reached"])]:
        path = out / f"{name}.csv"
        if path.exists():
            expected = data.reset_index(drop=True)
            expected = expected.where(expected.notna(), np.nan)
            pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"),
                                          expected, check_dtype=False, atol=1e-11)
        else:
            data.to_csv(path, index=False, mode="x")
    print("Verified", len(episodes), "episodes", episodes.steps.sum(), "steps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--scenes", nargs="+", choices=SCENARIO_NAMES, default=SCENARIO_NAMES)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        analyze(args.out)
    else:
        run(args.out, args.scenes)
