"""Phase 9.3 only. Paired B/E pilot and replay for the two passage switches."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import yaml

from environment.simulator import Simulator
from evaluation.continuous_collision import continuous_collision_metrics
from evaluation.passage_crossings import crossings
from experiments.benchmark import ROOT, _write_rows, build_planner, load_config, run_episode
from experiments.scenarios import NARROW_VARIANTS as VARIANTS
from scripts.phase9_validate import MODES, SEEDS, summarize

SCENES = ("B", "E")
ORDER_STREAM = 93
KEYS = ["scenario", "seed", "algorithm", "mode"]


def block_order(scene, seed):
    options = list(product(VARIANTS, MODES))
    rng = np.random.default_rng([ORDER_STREAM, ord(scene), seed])
    return [options[i] for i in rng.permutation(len(options))]


def schedule():
    for scene, seed in product(SCENES, SEEDS):
        for pos, (name, mode) in enumerate(block_order(scene, seed), 1):
            yield (scene, seed, name, mode), pos


class PassageTrace:
    """Collect decisions outside plan time. Score actual motion after the episode."""

    def __init__(self):
        self.frames = []
        self.rows = []

    def record(self, planner, before, after):
        if not self.frames:
            self.frames.append(before)
        self.frames.append(after)
        t = getattr(planner, "narrow", None)
        target = getattr(planner, "escape_target", None)
        active = t is not None and t.gate is not None
        guide = "none" if target is None else "flank"
        if active and planner.narrow_guidance:
            guide = t.stage
        tx, ty = target or (np.nan, np.nan)
        cx, cy = t.gate.points[1] if active else (np.nan, np.nan)
        self.rows.append(dict(
            x=after.robot.x, y=after.robot.y, guide=guide, target_x=tx, target_y=ty,
            tracked_stage=t.stage if t else "off", event=t.event if t else "off",
            center_x=cx, center_y=cy, route_gap_m=t.clearance if active else np.nan,
            relaxed_samples=getattr(planner, "relaxed_samples", 0),
            flank_count=getattr(planner, "escape_count", 0),
            crossing="none", gate=np.nan, offset_m=np.nan,
        ))

    def finish(self, cfg):
        radius = cfg["robot"]["radius"]
        dt = cfg["simulation"]["dt"]
        for i, row in enumerate(self.rows):
            gap = continuous_collision_metrics(self.frames[i:i+2], dt=dt, robot_radius=radius)
            row["continuous_gap_m"] = gap["continuous_min_clearance_m"]
        # Keep every forward crossing in actions. Count each wall once by first crossing.
        first = {}
        for e in crossings(self.frames, radius):
            self.rows[e.step - 1].update(crossing=e.kind, gate=e.gate, offset_m=e.offset)
            first.setdefault(e.gate, e.kind)
        data = pd.DataFrame(self.rows)
        counts = {kind: list(first.values()).count(kind) for kind in ("through", "outside", "blocked")}
        counts.update(guide_steps=int(data.guide.isin(["entry", "center", "exit"]).sum()),
                      flank_steps=int(data.guide.eq("flank").sum()),
                      relaxed_steps=int(data.relaxed_samples.gt(0).sum()),
                      failed_guides=int(data.event.isin(["stalled", "blocked"]).sum()))
        return data, counts


def summary(episodes, actions):
    table = summarize(episodes, actions)
    for i, row in table.iterrows():
        group = episodes[(episodes.algorithm == row.algorithm) & (episodes["mode"] == row["mode"])]
        if row.scenario != "all":
            group = group[group.scenario == row.scenario]
        for key in ("through", "outside", "blocked", "guide_steps", "flank_steps",
                    "relaxed_steps", "failed_guides", "deadline_misses"):
            table.at[i, key] = group[key].sum(min_count=1)
        table.at[i, "min_gap_m"] = group.continuous_min_clearance_m.min()
    return table


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("narrow pilot requires an empty directory")
    cfg = load_config()
    snapshot = dict(config=cfg, variants=VARIANTS, scenarios=list(SCENES), seeds=list(SEEDS),
                    deadlines_ms=MODES, order_stream=ORDER_STREAM, base="BARA-Lite")
    (out / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    episodes = []
    for key, pos in schedule():
        scene, seed, name, mode = key
        log = PassageTrace()
        result = run_episode(scene, seed, name, cfg, deadline_ms=MODES[mode],
                             trace=True, on_step=log.record)
        extra, counts = log.finish(cfg)
        trace = pd.concat([pd.DataFrame(result.pop("actions")), extra], axis=1)
        brake = trace.source.eq("brake")
        result.update(mode=mode, order_position=pos, **counts,
                      longest_brake_run=int(brake.groupby((~brake).cumsum()).sum().max()))
        trace.assign(**dict(zip(KEYS, key))).to_csv(out / "actions.csv.gz", mode="a",
                                                    header=not episodes, index=False)
        episodes.append(result)
        _write_rows(out / "episodes.csv", episodes)
        if pos == len(VARIANTS) * len(MODES):
            print(scene, seed, len(episodes), "episodes", flush=True)
    actions = pd.read_csv(out / "actions.csv.gz", float_precision="round_trip")
    table = summary(pd.DataFrame(episodes), actions)
    table.to_csv(out / "summary.csv", index=False)
    return table


def paired_times(out):
    """Interleave plan calls on the saved native Narrow observations, without braking."""
    out = Path(out)
    dest = out / "paired.csv.gz"
    if dest.exists():
        raise FileExistsError(dest)
    cfg = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))["config"]
    actions = pd.read_csv(out / "actions.csv.gz", float_precision="round_trip")
    native = actions[(actions.algorithm == "BARA-Narrow") & (actions["mode"] == "native")]
    records = []
    for scene, seed in product(SCENES, SEEDS):
        trace = native[(native.scenario == scene) & (native.seed == seed)]
        planners = [build_planner(name, seed, cfg) for name in ("BARA-Lite", "BARA-Narrow")]
        sim = Simulator(scene, robot_params=planners[0].params, **cfg["simulation"])
        obs, done, _ = sim.reset(seed)
        rng = np.random.default_rng([ORDER_STREAM, ord(scene), seed, 1])
        for step in trace.itertuples():
            first = int(rng.integers(2))
            times = [0., 0.]
            for i in (first, 1 - first):
                start = perf_counter_ns()
                action, _ = planners[i].plan(obs)
                times[i] = (perf_counter_ns() - start) / 1e6
                if i and action != (step.planned_v, step.planned_w):
                    raise ValueError(f"paired replay mismatch {scene} {seed} at {step.step}")
            records.append(dict(scenario=scene, seed=seed, step=step.step, narrow_first=first,
                                lite_ms=times[0], narrow_ms=times[1]))
            obs, done, _ = sim.step((step.planned_v, step.planned_w))
        if not done:
            raise ValueError(f"incomplete paired replay {scene} {seed}")
    table = pd.DataFrame(records)
    table.to_csv(dest, index=False, mode="x")
    return table


def audit(out):
    """Replan from observed frames. Use saved times for strict deadline decisions."""
    out = Path(out)
    snapshot = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
    cfg = snapshot["config"]
    if (snapshot["variants"] != VARIANTS or snapshot["deadlines_ms"] != MODES
            or snapshot["seeds"] != list(SEEDS) or snapshot["scenarios"] != list(SCENES)
            or snapshot["order_stream"] != ORDER_STREAM):
        raise ValueError("pilot design mismatch")
    episodes = pd.read_csv(out / "episodes.csv", float_precision="round_trip")
    actions = pd.read_csv(out / "actions.csv.gz", float_precision="round_trip")
    if (list(zip(episodes[KEYS].itertuples(index=False, name=None), episodes.order_position))
            != list(schedule()) or episodes.steps.sum() != len(actions)):
        raise ValueError("incomplete narrow pilot")
    traces = actions.groupby(KEYS)
    for row in episodes.itertuples():
        key = row.scenario, row.seed, row.algorithm, row.mode
        tr = traces.get_group(key).reset_index(drop=True)
        deadline = MODES[row.mode]
        late = tr.planning_ms.gt(deadline) if deadline else pd.Series(False, index=tr.index)
        if (not np.array_equal(tr.step, np.arange(1, row.steps + 1))
                or not np.isfinite(tr.planning_ms).all() or tr.planning_ms.lt(0).any()
                or not np.array_equal(tr.source, np.where(late, "brake", "plan"))
                or (deadline and late.sum() != row.deadline_misses)
                or late.groupby((~late).cumsum()).sum().max() != row.longest_brake_run
                or tr.risk_evaluations.sum() != row.risk_evaluations):
            raise ValueError(f"invalid trace {key}")
        np.testing.assert_allclose(
            [tr.planning_ms.mean(), tr.planning_ms.quantile(.95), tr.planning_ms.max()],
            [row.planning_time_mean_ms, row.planning_time_p95_ms, row.planning_time_max_ms])
        p = build_planner(row.algorithm, row.seed, cfg)
        sim = Simulator(row.scenario, robot_params=p.params, **cfg["simulation"])
        obs, _, _ = sim.reset(row.seed)
        log = PassageTrace()
        for step in tr.itertuples():
            command, debug = p.plan(obs)
            before = obs
            obs, done, info = sim.step((0., 0.) if step.source == "brake" else command)
            log.record(p, before, obs)
            if (command != (step.planned_v, step.planned_w) or done != (step.step == row.steps)
                    or (obs.robot.v, obs.robot.w) != (step.executed_v, step.executed_w)
                    or debug.risk_evaluations != step.risk_evaluations):
                raise ValueError(f"replay mismatch {key} at {step.step}")
        extra, counts = log.finish(cfg)
        pd.testing.assert_frame_equal(tr[extra.columns], extra, check_dtype=False, atol=1e-11)
        if (not info[row.outcome] or not getattr(row, row.outcome)
                or any(getattr(row, k) != v for k, v in counts.items())
                or (extra.continuous_gap_m.min() < 0) != row.continuous_collision
                or abs(extra.continuous_gap_m.min() - row.continuous_min_clearance_m) > 1e-11):
            raise ValueError(f"episode mismatch {key}")
    pd.testing.assert_frame_equal(pd.read_csv(out / "summary.csv"), summary(episodes, actions),
                                  check_dtype=False, atol=1e-11)
    print(f"Replayed {len(episodes)} episodes and {len(actions)} steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase9_narrow")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired:
        pairs = paired_times(args.out)
        print(pairs.groupby(["scenario", "seed"])[["lite_ms", "narrow_ms"]].mean())
    elif args.audit:
        audit(args.out)
    else:
        run(args.out)
