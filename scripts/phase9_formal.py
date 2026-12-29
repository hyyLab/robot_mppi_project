"""Phase 9.5. Serial historical validation with a separate checkpoint per batch and scene."""

import argparse
from itertools import product
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

from algorithms.bara_mppi import BARALite
from evaluation.phase9_ablation import summarize
from evaluation.phase9_formal import ALGORITHMS, BATCHES, PAIRS, comparisons
from experiments.benchmark import ROOT, _read_rows, build_planner, load_config, planner_config
from experiments.scenarios import SCENARIO_NAMES
from scripts.phase9_ablation import audit_scene, check_prefix, run_scene, save_tables
from scripts.phase9_narrow import MODES

OUT = ROOT / "results" / "phase9_formal"
PLAN = ROOT / "docs" / "PHASE9_FORMAL_PLAN.md"
FROZEN = ROOT / "config" / "phase9_formal.yaml"
ORDER_STREAM = 95


def schedule(batch, scene):
    arms = list(product(ALGORITHMS, MODES))
    for seed in BATCHES[batch]:
        order = np.random.default_rng([ORDER_STREAM, SCENARIO_NAMES.index(scene), seed])
        for pos, i in enumerate(order.permutation(len(arms)), 1):
            yield (scene, seed, *arms[i]), pos


def design():
    """Check resolved settings, including fixed constructor arguments absent from benchmark.yaml."""
    spec = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    cfg = spec["config"]
    plan = PLAN.read_text(encoding="utf-8")
    if (cfg != load_config() or spec["candidate"] != "Lite-Guide"
            or spec["streams"] != dict(control=31, risk=32, order=ORDER_STREAM)
            or tuple(re.findall(r"^\d+\. ([\w-]+)", plan, re.M)) != ALGORITHMS
            or MODES != {"native": None, "deadline": 8.0}):
        raise ValueError("configuration differs from frozen protocol")

    variants = {}
    for name in ALGORITHMS:
        cls, inputs = planner_config(cfg, name)
        p = build_planner(cls, 0, inputs)
        evaluator = getattr(p, "risk_evaluator", None)
        resolved = dict(
            planner=type(p).__name__,
            mc_checkpoints=list(evaluator.checkpoints) if evaluator else [],
            mc_samples=getattr(p, "mc_samples", None),
            **{key: getattr(p, key, False) for key in (
                "narrow_guidance", "narrow_barrier", "adaptive_exploration",
                "escape_enabled", "risk_budget_enabled", "shared_worlds")},
        )
        for key, expected in cfg["mppi"].items():
            if not np.array_equal(getattr(p, key), expected):
                raise ValueError(f"{name} differs from frozen {key}")
        for key, stream in (("rng", "control"), ("risk_rng", "risk")):
            if key == "risk_rng" and evaluator is None and not resolved["mc_samples"]:
                continue
            expected = np.random.default_rng([0, spec["streams"][stream]])
            if getattr(p, key).bit_generator.state != expected.bit_generator.state:
                raise ValueError(f"{name} differs from frozen {stream} stream")
        if name == spec["candidate"]:
            if (type(p) is not BARALite or not evaluator.shared_worlds
                    or evaluator.confidence != cfg["bara"]["confidence"]):
                raise ValueError("unexpected Lite-Guide evaluator")
            for key, expected in spec["effective"].items():
                value = resolved[key] if key in resolved else getattr(p, key)
                if not np.array_equal(value, expected):
                    raise ValueError(f"Lite-Guide differs from frozen {key}")
        variants[name] = resolved
    return dict(**spec, variants=variants, algorithms=list(ALGORITHMS), pairs=PAIRS,
                batches={k: list(v) for k, v in BATCHES.items()},
                scenarios=list(SCENARIO_NAMES), modes=MODES, bootstrap_draws=5000,
                bootstrap_seed=5000, holm_family_size=24, preregistration=plan)


def _config(out, *, create=False):
    settings = design()
    snapshot = out / "config.yaml"
    if create and not snapshot.exists():
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("new run requires an empty directory")
        with snapshot.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(settings, handle, allow_unicode=True, sort_keys=False)
    if yaml.safe_load(snapshot.read_text(encoding="utf-8")) != settings:
        raise ValueError("configuration differs from checkpoint")
    return settings["config"]


def _require_complete(out, batch, scene):
    folder = out / batch
    check_prefix(_read_rows(folder / f"episodes_{scene}.csv"), scene,
                 folder / f"actions_{scene}.csv.gz", expected=list(schedule(batch, scene)))


def run(out, batch, scenes=SCENARIO_NAMES):
    """Disallow skipping earlier blocks. Repeating completed blocks does not retime them."""
    if (batch not in BATCHES or not scenes
            or tuple(scenes) != tuple(s for s in SCENARIO_NAMES if s in scenes)):
        raise ValueError("expected a historical batch and ordered scenes")
    cfg = _config(out, create=True)
    if batch == "second":
        for scene in SCENARIO_NAMES:
            _require_complete(out, "first", scene)
    folder = out / batch
    folder.mkdir(exist_ok=True)
    for scene in SCENARIO_NAMES:
        if scene in scenes:
            run_scene(folder, scene, cfg, list(schedule(batch, scene)), len(ALGORITHMS) * len(MODES))
        else:
            _require_complete(out, batch, scene)
        if scene == scenes[-1]:
            break


def merge_blocks(blocks, batch):
    """Keep nullable crossing fields numeric even in scenes with no crossings."""
    for data in blocks:
        for field in ("crossing_min_clearance_m", "crossing_time_s", "crossing_obstacle_index"):
            data[field] = pd.to_numeric(data[field], errors="raise")
    return pd.concat(blocks, ignore_index=True).assign(batch=batch)


def analyze(out, batch):
    """Replay executed motion with stored deadlines and publish only complete batches."""
    cfg = _config(out)
    folder = out / batch
    blocks = []
    for scene in SCENARIO_NAMES:
        data = audit_scene(folder, scene, cfg, expected=list(schedule(batch, scene)))
        checkpoints = data.algorithm.map({"BARA-full": "128/384", "BARA-Lite": "128",
                                          "Lite-Guide": "128"}).fillna("")
        if (not data.config_num_samples.eq(cfg["mppi"]["num_samples"]).all()
                or not data.config_horizon.eq(cfg["mppi"]["horizon"]).all()
                or not data.config_mc_checkpoints.fillna("").eq(checkpoints).all()):
            raise ValueError(f"wrong recorded budget in {scene}")
        blocks.append(data)
    episodes = merge_blocks(blocks, batch)
    table = summarize(episodes).assign(batch=batch)
    contrasts = comparisons(episodes)
    save_tables(folder, episodes, table, contrasts)
    print(table.loc[(table.scenario == "all") & (table.algorithm == "Lite-Guide"),
                    ["batch", "mode", "reached", "collision", "continuous_only",
                     "episode_mean_ms", "miss_rate", "net_loss"]].to_string(index=False))
    return episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch", choices=BATCHES, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--scenes", nargs="+", choices=SCENARIO_NAMES, default=SCENARIO_NAMES)
    action.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        analyze(args.out, args.batch)
    else:
        run(args.out, args.batch, args.scenes)
