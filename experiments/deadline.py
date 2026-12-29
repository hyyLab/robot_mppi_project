"""Run the seven phase-five planners serially with a shared planning deadline.

python -m experiments.deadline --scenarios A B C D E F --seeds 30 --deadline-ms 8
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import yaml

from .benchmark import ROOT, _read_rows, _write_rows, load_config, run_episode
from .scenarios import ALGORITHM_NAMES, SCENARIO_NAMES, canonical_scenario, resolve_scenarios


OUT = ROOT / "results" / "phase8_deadline"
ORDER_STREAM = 8
ACTION_COLUMNS = ("step", "planning_ms", "source", "planned_v", "planned_w",
                  "executed_v", "executed_w")


def algorithm_order(scenario: str, seed: int) -> tuple[str, ...]:
    """Use a stream separate from both the scene and each planner's RNG."""
    index = SCENARIO_NAMES.index(canonical_scenario(scenario))
    rng = np.random.default_rng([ORDER_STREAM, index, seed])
    return tuple(ALGORITHM_NAMES[i] for i in rng.permutation(len(ALGORITHM_NAMES)))


def _append_actions(path: Path, key: tuple, actions: list[dict]) -> int:
    # Each episode is a complete gzip member. Only the small episode table
    # needs an atomic rewrite. Store its corresponding committed byte offset.
    header = not path.exists() or path.stat().st_size == 0
    with gzip.open(path, "at", encoding="utf-8", newline="", compresslevel=5) as stream:
        writer = csv.writer(stream)
        if header:
            writer.writerow(("scenario", "seed", "algorithm", *ACTION_COLUMNS))
        for action in actions:
            writer.writerow((*key, *(action[col] for col in ACTION_COLUMNS)))
    return path.stat().st_size


def _resume(scene: str, rows: list[dict], trace: Path, deadline_ms: float) -> dict[int, int]:
    """Reject inconsistent schedules and discard only uncommitted trace bytes."""
    counts = {}
    offset = 0
    for row in rows:
        seed = int(row["seed"])
        pos = counts.get(seed, 0)
        order = algorithm_order(scene, seed)
        if (row["scenario"] != scene or row["deadline_ms"] != deadline_ms
                or pos >= len(order) or row["algorithm"] != order[pos]
                or row["order_position"] != pos + 1 or row["run_order"] != "|".join(order)
                or row["trace_end"] <= offset):
            raise ValueError(f"inconsistent checkpoint for {scene} seed {seed}")
        counts[seed] = pos + 1
        offset = row["trace_end"]
    size = trace.stat().st_size if trace.exists() else 0
    if size < offset:
        raise ValueError(f"missing committed actions for {scene}")
    if size > offset:
        with trace.open("r+b") as stream:
            stream.truncate(offset)
    return counts


def run_deadline(cfg=None, *, scenarios=SCENARIO_NAMES, seeds=range(30),
                 deadline_ms=8.0, out=OUT) -> None:
    scenarios = resolve_scenarios(scenarios)
    seeds = tuple(dict.fromkeys(int(seed) for seed in seeds))
    if not seeds or min(seeds) < 0:
        raise ValueError("provide nonnegative seeds")
    if not np.isfinite(deadline_ms) or deadline_ms <= 0:
        raise ValueError("deadline_ms must be positive and finite")
    cfg = cfg or load_config()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "deadline_config.yaml"
    settings = dict(config=cfg, deadline_ms=float(deadline_ms), order_stream=ORDER_STREAM,
                    algorithms=list(ALGORITHM_NAMES), scenes=list(SCENARIO_NAMES))
    if snapshot.exists():
        if yaml.safe_load(snapshot.read_text(encoding="utf-8")) != settings:
            raise ValueError("configuration differs from checkpoint, use another --out")
    else:
        if any(out.iterdir()):
            raise ValueError("new deadline run needs an empty directory")
        snapshot.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")

    for scene in scenarios:
        checkpoint = out / f"episodes_{scene}.csv"
        trace = out / f"actions_{scene}.csv.gz"
        rows = _read_rows(checkpoint)
        counts = _resume(scene, rows, trace, deadline_ms)
        for seed in seeds:
            order = algorithm_order(scene, seed)
            for pos, algorithm in enumerate(order, start=1):
                if pos <= counts.get(seed, 0):
                    continue
                key = (scene, seed, algorithm)
                row = run_episode(*key, cfg, deadline_ms=deadline_ms)
                row.update(order_position=pos, run_order="|".join(order),
                           trace_end=_append_actions(trace, key, row.pop("actions")))
                rows.append(row)
                _write_rows(checkpoint, rows)
            print(scene, "seed", seed, "complete,", len(rows), "episodes", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIO_NAMES)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seeds", type=int, default=30, help="number of seeds starting at zero")
    group.add_argument("--seed-values", type=int, nargs="+")
    parser.add_argument("--deadline-ms", type=float, default=8.0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    run_deadline(scenarios=args.scenarios, seeds=args.seed_values or range(args.seeds),
                 deadline_ms=args.deadline_ms, out=args.out)


if __name__ == "__main__":
    main()
