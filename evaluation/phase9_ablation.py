"""Paired summaries and predeclared comparisons for the phase 9.4 pilot."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .statistics import bootstrap_ci
from .validation import AUDIT, PRIMARY, _check_design, _seed_swap_p, holm


MODES = ("native", "deadline")
KEYS = ["algorithm", "seed", "scenario"]
COUNTS = (*PRIMARY, "timeout", *AUDIT, "through", "outside", "blocked",
          "guide_steps", "flank_steps", "relaxed_steps", "failed_guides")


def _matched_frames(episodes):
    """Reject missing, duplicate or shifted keys before aligning by labels."""
    if episodes["mode"].isna().any() or set(episodes["mode"]) != set(MODES):
        raise ValueError("both native and deadline episodes are required")
    frames = {}
    for mode in MODES:
        frame = episodes.loc[episodes["mode"] == mode]
        _check_design(frame)
        if (not frame.timeout.isin([0, 1]).all()
                or not frame[[*PRIMARY, "timeout"]].sum(axis=1).eq(1).all()):
            raise ValueError("each episode must have one outcome")
        frames[mode] = frame.set_index(KEYS).sort_index()
    if not frames["native"].index.equals(frames["deadline"].index):
        raise ValueError("native and deadline keys differ")
    return frames


def summarize(episodes):
    """Weight planning cost and clearance by episode, deadline misses by step.

    Completion time is conditional on arrival. Simulated duration and the
    minima include collisions and timeouts. Positive net_loss means fewer
    arrivals under the deadline, while lost also counts offsetting failures.
    """
    frames = _matched_frames(episodes)
    rows = []
    for mode, frame in frames.items():
        limited = mode == "deadline"
        if (frame.steps <= 0).any() or not np.isfinite(frame.steps).all():
            raise ValueError("expected positive episode lengths")
        if limited and not frame.deadline_misses.between(0, frame.steps).all():
            raise ValueError("missing or invalid deadline misses")
        loss = frames["native"].reached.astype(int) - frame.reached.astype(int)
        frame = frame.assign(lost=loss.gt(0), gained=loss.lt(0))
        for algorithm, block in frame.groupby(level="algorithm"):
            dynamic = block[block.index.get_level_values("scenario").isin(("C", "D", "F"))]
            scopes = [("all", block), ("CDF", dynamic), *block.groupby(level="scenario")]
            for scenario, data in scopes:
                if data.empty:
                    continue
                n = len(data)
                steps = int(data.steps.sum())
                counts = {name: int(data[name].sum()) for name in COUNTS}
                misses = int(data.deadline_misses.sum()) if limited else np.nan
                lost = int(data.lost.sum()) if limited else np.nan
                gained = int(data.gained.sum()) if limited else np.nan
                rows.append(dict(
                    mode=mode, algorithm=algorithm, scenario=scenario, n=n, steps=steps, **counts,
                    reached_rate=counts["reached"] / n, collision_rate=counts["collision"] / n,
                    deadline_misses=misses, miss_rate=misses / steps,
                    lost=lost, gained=gained, net_loss=lost - gained,
                    episode_mean_ms=data.planning_time_mean_ms.mean(),
                    episode_p95_mean_ms=data.planning_time_p95_ms.mean(),
                    step_max_ms=data.planning_time_max_ms.max(),
                    mean_discrete_gap_m=data.min_clearance_m.mean(),
                    min_discrete_gap_m=data.min_clearance_m.min(),
                    mean_gap_m=data.continuous_min_clearance_m.mean(),
                    min_gap_m=data.continuous_min_clearance_m.min(),
                    completion_s=data.loc[data.reached.eq(1), "task_completion_time_s"].mean(),
                    sim_time_s=data.sim_time_s.mean(),
                    risk_evaluations=int(data.risk_evaluations.sum()),
                    risk_per_step=(data.risk_evaluations / data.steps).mean(),
                ))
    return pd.DataFrame(rows)


def comparisons(episodes, pairs):
    """Compare first minus second. Each test has one pooled Holm family.

    Within each method the family spans all pairs, both modes and both
    binary endpoints. B and E are exploratory and excluded from adjustment.
    """
    frames = _matched_frames(episodes)
    pairs = list(pairs)
    names = set(episodes.algorithm)
    if (not pairs or any(a == b or a not in names or b not in names for a, b in pairs)
            or len(set(map(frozenset, pairs))) != len(pairs)):
        raise ValueError("expected distinct comparisons of observed algorithms")
    rows = []
    for mode, frame in frames.items():
        design = frame[list(PRIMARY)].astype(int)
        for name, baseline in pairs:
            delta = design.loc[name] - design.loc[baseline]
            for metric in PRIMARY:
                table = delta[metric].unstack("scenario")
                scopes = [("all", table)]
                scopes.extend((scene, table[[scene]]) for scene in ("B", "E") if scene in table)
                for scene, values in scopes:
                    diff = values.to_numpy()
                    x, y = int((diff > 0).sum()), int((diff < 0).sum())
                    p = binomtest(x, x + y, .5).pvalue if x + y else 1.
                    # Balanced design: resampling seed means retains every
                    # scenario and both paired outcomes within each draw.
                    lo, hi = bootstrap_ci(diff.mean(axis=1), n_resamples=5000, seed=5000)
                    rows.append(dict(
                        mode=mode, algorithm=name, baseline=baseline, scenario=scene,
                        metric=metric, n=diff.size, n_seeds=len(diff),
                        algorithm_only=x, baseline_only=y, difference=diff.mean(),
                        ci_low=lo, ci_high=hi, mcnemar_p=p,
                        seed_swap_p=_seed_swap_p(diff.sum(axis=1)),
                    ))
    result = pd.DataFrame(rows)
    primary = result.scenario.eq("all")
    for test in ("mcnemar", "seed_swap"):
        result.loc[primary, test + "_holm_p"] = holm(result.loc[primary, test + "_p"])
    return result
