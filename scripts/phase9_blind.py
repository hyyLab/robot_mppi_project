"""Phase 9.6. Run the reserved batch serially or audit all six finished blocks."""

import argparse
from itertools import product
import re

import numpy as np
import pandas as pd
import yaml

from evaluation.phase9_ablation import summarize
from evaluation.phase9_blind import acceptance, comparisons
from evaluation.validation import PRIMARY
from experiments.benchmark import ROOT, _read_rows
from scripts import phase9_formal as formal
from scripts.phase9_ablation import audit_scene, check_prefix, run_scene, save_tables

OUT = ROOT / "results" / "phase9_blind"
PLAN = ROOT / "docs" / "PHASE9_BLIND_PLAN.md"
FROZEN = ROOT / "config" / "phase9_blind.yaml"


def design():
    """Check constructor settings on seed zero. Never expand or schedule the holdout here."""
    spec = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    plan = PLAN.read_text(encoding="utf-8")
    resolved = formal.design()
    archived = yaml.safe_load((formal.OUT / "config.yaml").read_text(encoding="utf-8"))
    if resolved != archived:
        raise ValueError("resolved planners differ from the phase 9.5 snapshot")
    shared = ("candidate", "algorithms", "scenarios", "modes", "bootstrap_draws",
              "bootstrap_seed", "holm_family_size")
    if (any(spec[key] != archived[key] for key in shared)
            or spec["algorithms"] != re.findall(r"^\d+\. ([\w-]+)", plan, re.M)
            or list(spec["modes"]) != ["native", "deadline"]
            or spec["streams"] != dict(control=31, risk=32, order=96)
            or (spec["seed_first"], spec["seed_last"]) != (2000, 2029)
            or tuple(spec["endpoints"]) != PRIMARY or spec["alpha"] != .05):
        raise ValueError("configuration differs from blind protocol")
    return dict(**spec, config=resolved["config"], effective=resolved["effective"],
                variants=resolved["variants"], pairs=resolved["pairs"], preregistration=plan)


def _config(*, create=False):
    settings = design()
    path = OUT / "config.yaml"
    if create and not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError("new blind run requires an empty directory")
        with path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(settings, stream, allow_unicode=True, sort_keys=False)
    if not path.exists() or yaml.safe_load(path.read_text(encoding="utf-8")) != settings:
        raise ValueError("missing or inconsistent blind snapshot")
    return settings


def schedule(settings, scene):
    arms = list(product(settings["algorithms"], settings["modes"]))
    index = settings["scenarios"].index(scene)
    for seed in range(settings["seed_first"], settings["seed_last"] + 1):
        rng = np.random.default_rng([settings["streams"]["order"], index, seed])
        for pos, i in enumerate(rng.permutation(len(arms)), 1):
            yield (scene, seed, *arms[i]), pos


def _blocks(settings, *, resume=False):
    """Reject gaps before timing, and require the entire cohort before replay."""
    blocks = {}
    incomplete = False
    for scene in settings["scenarios"]:
        expected = list(schedule(settings, scene))
        rows = _read_rows(OUT / f"episodes_{scene}.csv")
        actions = OUT / f"actions_{scene}.csv.gz"
        if incomplete and (rows or actions.exists()):
            raise ValueError(f"out-of-order blind checkpoint at {scene}")
        if resume and len(rows) < len(expected):
            incomplete = True
            # run_scene will validate the partial prefix and trim uncommitted bytes.
        else:
            check_prefix(rows, scene, actions, expected=expected)
        blocks[scene] = expected
    return blocks


def run():
    """Run A through F only, without publishing outcomes or restarting committed keys."""
    spec = _config(create=True)
    size = len(spec["algorithms"]) * len(spec["modes"])
    for scene, expected in _blocks(spec, resume=True).items():
        run_scene(OUT, scene, spec["config"], expected, size)


def analyze():
    """Replay saved actions with their original timings. Never start a new trial."""
    spec = _config()
    blocks = []
    for scene, expected in _blocks(spec).items():
        data = audit_scene(OUT, scene, spec["config"], expected=expected)
        budgets = {name: "/".join(map(str, variant["mc_checkpoints"]))
                   for name, variant in spec["variants"].items()}
        mppi = spec["config"]["mppi"]
        if (not data.config_num_samples.eq(mppi["num_samples"]).all()
                or not data.config_horizon.eq(mppi["horizon"]).all()
                or not data.config_mc_checkpoints.fillna("").eq(data.algorithm.map(budgets)).all()):
            raise ValueError(f"wrong recorded budget in {scene}")
        blocks.append(data)

    episodes = formal.merge_blocks(blocks, "blind")
    contrasts = comparisons(episodes, range(spec["seed_first"], spec["seed_last"] + 1))
    table = summarize(episodes).assign(batch="blind")
    checks = acceptance(table, spec["acceptance"])
    save_tables(OUT, episodes, table, contrasts)
    path = OUT / "acceptance.csv"
    if not path.exists():
        checks.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"), checks,
                                  check_dtype=False, check_exact=True)
    print(contrasts[["mcnemar_holm_p", "seed_swap_holm_p"]].le(spec["alpha"]).sum())
    print(checks.to_string(index=False))
    print(checks.groupby("target").passed.agg(["sum", "size"]))
    return episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="check registration only")
    action.add_argument("--run", action="store_true", help="start or resume the full blind batch")
    action.add_argument("--analyze", action="store_true", help="audit the complete batch only")
    args = parser.parse_args(argv)
    if args.check:
        spec = design()
        print("Blind protocol checked, no trials scheduled.", spec["acceptance"])
    elif args.run:
        run()
    else:
        analyze()


if __name__ == "__main__":
    main()
