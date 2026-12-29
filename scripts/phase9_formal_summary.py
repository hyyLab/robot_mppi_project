"""Check both stored batches and score the preregistered targets without running a simulator."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.phase9_ablation import summarize
from evaluation.phase9_formal import BATCHES, comparisons
from experiments.benchmark import ROOT, _read_rows
from experiments.scenarios import SCENARIO_NAMES
from scripts.phase9_formal import OUT, _config, _require_complete, merge_blocks


def acceptance(summary, batch):
    """Thresholds use unrounded values. Distinguish the stretch and zero-collision targets."""
    rows = []
    guide = summary.loc[summary.algorithm == "Lite-Guide"].set_index(["mode", "scenario"])
    native, deadline = guide.loc["native"], guide.loc["deadline"]
    n, d = native.loc["all"], deadline.loc["all"]
    if (n.n != 180 or d.n != 180 or
            any(not g.loc[list(SCENARIO_NAMES), "n"].eq(30).all() for g in (native, deadline))):
        raise ValueError("incomplete acceptance denominators")

    def check(mode, metric, value, limit, *, minimum=False, scope="all", target="required"):
        if not np.isfinite(value):
            raise ValueError(f"missing {metric}")
        rows.append(dict(batch=batch, mode=mode, scenario=scope, metric=metric, target=target,
                         value=value, operator=">=" if minimum else "<=", limit=limit,
                         passed=bool(value >= limit if minimum else value <= limit)))

    check("native", "reached", n.reached, {"first": 157, "second": 154}[batch], minimum=True)
    if batch == "first":
        check("native", "reached", n.reached, 165, minimum=True, target="stretch")
    for scope, limit in (("B", 15), ("E", 30), ("CDF", 89)):
        check("native", "reached", native.at[scope, "reached"], limit, minimum=True, scope=scope)
    check("native", "collision", n.collision, 0)
    check("native", "continuous_only", n.continuous_only, 0)
    check("native", "episode_mean_ms", n.episode_mean_ms, 3)
    check("native", "episode_p95_mean_ms", native.at["F", "episode_p95_mean_ms"], 8, scope="F")
    for scope in ("all", *SCENARIO_NAMES):
        check("deadline", "miss_rate", deadline.at[scope, "miss_rate"],
              .01 if scope == "all" else .03, scope=scope)
    check("deadline", "net_loss", d.net_loss, 3)
    check("deadline", "collision", d.collision, 0, target="zero")
    check("deadline", "collision", d.collision, 1)
    check("deadline", "continuous_only", d.continuous_only, 0, target="audit")
    return pd.DataFrame(rows)


def _read(path):
    return pd.read_csv(path, float_precision="round_trip")


def _same(path, data):
    pd.testing.assert_frame_equal(_read(path), data.reset_index(drop=True),
                                  check_dtype=False, check_exact=True)


def history(episodes, batch):
    """Compare the common native arms with phases 5 and 7 by exact episode key."""
    phase = {"first": "phase5_benchmark", "second": "phase7_benchmark"}[batch]
    old = _read(ROOT / "results" / phase / f"{phase}_episodes.csv")
    keys = ["algorithm", "scenario", "seed"]
    arms = ["MPPI", "RiskMPPI", "DRPAMPPI", "BARA-full"]
    current = episodes.loc[episodes["mode"].eq("native") & episodes.algorithm.isin(arms)]
    previous = old[old.algorithm.isin(arms)]
    aligned = current.merge(previous, on=keys, suffixes=("", "_prior"), validate="1:1")
    if len(current) != 720 or len(previous) != 720 or len(aligned) != 720:
        raise ValueError("incomplete historical pairs")
    rows = []
    for name, data in aligned.groupby("algorithm"):
        row = dict(batch=batch, history=phase, algorithm=name, n=len(data),
                   reached=int(data.reached.sum()), prior_reached=int(data.reached_prior.sum()),
                   mean_ms=data.planning_time_mean_ms.mean(),
                   prior_mean_ms=data.planning_time_mean_ms_prior.mean())
        for field in ("outcome", "steps", "risk_evaluations", "path_length_m", "min_clearance_m"):
            a, b = data[field], data[field + "_prior"]
            same = np.isclose(a, b, rtol=0, atol=1e-11) if field.endswith("_m") else a == b
            row[field + "_mismatches"] = int((~same).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def verify(out):
    """Verify all existing CSVs first. Never fill a missing block or launch a planner."""
    _config(out)
    checks, historical = [], []
    for batch in BATCHES:
        folder = out / batch
        pieces = []
        for scene in SCENARIO_NAMES:
            _require_complete(out, batch, scene)
            pieces.append(pd.DataFrame(_read_rows(folder / f"episodes_{scene}.csv")))
        episodes = merge_blocks(pieces, batch)
        _same(folder / "episodes.csv", episodes)
        _same(folder / "failures.csv", episodes.loc[episodes.outcome != "reached"])
        table = summarize(episodes).assign(batch=batch)
        _same(folder / "summary.csv", table)
        tests = comparisons(episodes)
        _same(folder / "comparisons.csv", tests)
        checks.append(acceptance(table, batch))
        historical.append(history(episodes, batch))
        counts = tests[["mcnemar_holm_p", "seed_swap_holm_p"]].le(.05).sum()
        print(batch, len(episodes), "episodes", episodes.steps.sum(), "steps", counts.to_dict())
    for name, frames in (("acceptance", checks), ("history", historical)):
        data = pd.concat(frames, ignore_index=True)
        path = out / f"{name}.csv"
        if not path.exists():
            data.to_csv(path, index=False, mode="x")
        _same(path, data)
        print(name, len(data), "rows checked")
    return pd.concat(checks, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    result = verify(parser.parse_args().out)
    print(result.groupby(["batch", "target"]).passed.agg(["sum", "size"]))
