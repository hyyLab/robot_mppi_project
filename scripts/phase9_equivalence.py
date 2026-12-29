"""Compare native BARA-full against a local copy of the original risk module."""

import argparse
import csv
import gzip
import importlib.util
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
import yaml

from experiments.benchmark import Simulator, build_planner, load_config, planner_config
from experiments.scenarios import SCENARIO_NAMES


def load_reference(path):
    spec = importlib.util.spec_from_file_location("risk._reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.AdaptiveMCEvaluator


def compare(reference, out):
    cfg = load_config()
    name, cfg = planner_config(cfg, "BARA-full")
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    rows = []
    with gzip.open(out / "steps.csv.gz", "xt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "seed", "step", "first", "old_ms", "new_ms",
                         "old_v", "old_w", "new_v", "new_w", "risk_evaluations",
                         "same_counts", "max_bound_error"])
        for scene in SCENARIO_NAMES:
            for seed in range(3):
                old, new = [build_planner(name, seed, cfg) for _ in range(2)]
                ev = old.risk_evaluator
                old.risk_evaluator = reference(threshold=ev.threshold, confidence=ev.confidence,
                    checkpoints=ev.checkpoints, velocity_sigma=ev.velocity_sigma, rng=ev.rng)
                sim = Simulator(scene, robot_params=old.params, **cfg["simulation"])
                obs, done, info = sim.reset(seed)
                order = np.random.default_rng([91, ord(scene), seed])
                times = []
                max_control = max_bound = 0.0
                total = 0
                while not done:
                    first = int(order.integers(2))
                    ms, commands, debug = [0., 0.], [None, None], [None, None]
                    for i in (first, 1 - first):
                        planner = (old, new)[i]
                        tic = perf_counter_ns()
                        commands[i], debug[i] = planner.plan(obs)
                        ms[i] = (perf_counter_ns() - tic) / 1e6
                    times.append(ms)
                    same, error = True, 0.0
                    for a, b in ((old.last_risk_result, new.last_risk_result),
                                 (old.last_output_risk_result, new.last_output_risk_result)):
                        same &= (np.array_equal(a.samples, b.samples) and
                                 np.array_equal(a.hits, b.hits) and a.decisions == b.decisions)
                        error = max(error, abs(a.upper-b.upper).max(), abs(a.lower-b.lower).max())
                    writer.writerow([scene, seed, len(times), first, *ms, *commands[0], *commands[1],
                                     debug[0].risk_evaluations, int(same), error])
                    max_control = max(max_control, np.max(np.abs(np.subtract(*commands))))
                    max_bound = max(max_bound, error)
                    if not same or max_control > 1e-12 or max_bound > 1e-12 or debug[0] != debug[1]:
                        raise ValueError(f"risk or command mismatch {scene} {seed} step {len(times)}")
                    total += debug[0].risk_evaluations
                    obs, done, info = sim.step(commands[0])
                row = dict(scenario=scene, seed=seed, steps=len(times), **info,
                           risk_evaluations=total, max_control_error=max_control, max_bound_error=max_bound)
                for k, t in zip(("old", "new"), np.transpose(times)):
                    row[k+"_mean_ms"] = np.mean(t)
                    row[k+"_p95_ms"] = np.percentile(t, 95)
                rows.append(row)
                print(scene, seed, len(times), round(row["old_mean_ms"], 2),
                      round(row["new_mean_ms"], 2), flush=True)
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="trusted local adaptive_mc.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(load_reference(args.reference), args.out)
