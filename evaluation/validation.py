"""Balanced, paired seed-cluster analysis for the independent validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .statistics import bootstrap_ci

PRIMARY = ("reached", "collision")
AUDIT = ("continuous_collision", "interframe_crossing", "continuous_only")
SECONDARY = (
    "path_length_m", "task_completion_time_s", "min_clearance_m",
    "planning_time_mean_ms", "risk_evaluations", "continuous_min_clearance_m",
)


def holm(p_values) -> np.ndarray:
    """Step-down adjusted p-values in the original order, including ties."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("expected a vector of probabilities")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def _seed_swap_p(seed_totals: np.ndarray) -> float:
    """Exact two-sided paired randomization, swapping all scenes of a seed together.

    Each nonzero absolute difference contributes either +d or -d with equal
    probability under exchangeability. The centre bin represents a sum of zero.
    """
    probabilities = np.ones(1)
    for magnitude in np.abs(seed_totals):
        if magnitude:
            shift = 2 * int(magnitude)
            probabilities = (np.pad(probabilities, (0, shift)) +
                             np.pad(probabilities, (shift, 0))) / 2
    support = np.arange(len(probabilities)) - len(probabilities) // 2
    return float(probabilities[np.abs(support) >= abs(seed_totals.sum())].sum())


def _check_design(frame: pd.DataFrame) -> None:
    keys = ["scenario", "seed", "algorithm"]
    size = int(frame.scenario.nunique() * frame.seed.nunique() * frame.algorithm.nunique())
    if (frame.empty or frame[keys].isna().any().any() or len(frame) != size
            or frame.duplicated(keys).any()):
        raise ValueError("expected one episode per scenario, seed and algorithm")
    binary = [c for c in (*PRIMARY, *AUDIT) if c in frame]
    if not frame[binary].isin([0, 1]).all().all():
        raise ValueError("event indicators must be binary and complete")


def clustered_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Overall counts and rates. Resample seed means with all scenarios intact."""
    _check_design(frame)
    metrics = [c for c in (*PRIMARY, "timeout", *AUDIT) if c in frame]
    rows = []
    for algorithm, group in frame.groupby("algorithm"):
        clusters = group.groupby("seed")[metrics].mean()
        for metric in metrics:
            low, high = bootstrap_ci(clusters[metric])
            rows.append(dict(algorithm=algorithm, metric=metric, n=len(group),
                             n_seeds=len(clusters), count=int(group[metric].sum()),
                             rate=group[metric].mean(), ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def clustered_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    """BARA-full minus each baseline, matched by scenario and seed.

    Pooled intervals resample whole seeds. Exact McNemar treats discordant
    pairs as independent. The additional exact label-swap test preserves
    within-seed dependence. Each test has its own Holm family across the two
    primary outcomes and all baselines. Scene-specific p-values are exploratory.
    """
    _check_design(frame)
    metrics = [*PRIMARY, *(c for c in (*AUDIT, *SECONDARY) if c in frame)]
    if not np.isfinite(frame[metrics].to_numpy(dtype=float)).all():
        raise ValueError("paired metrics must be finite")
    indexed = frame.set_index(["algorithm", "seed", "scenario"])[metrics].sort_index()
    full = indexed.loc["BARA-full"]
    rows = []
    for baseline in sorted(set(frame.algorithm) - {"BARA-full"}):
        delta = full - indexed.loc[baseline]
        for metric in metrics:
            # Equal numbers of scenarios per seed make this equivalent to
            # sampling whole blocks and then averaging the resampled rows.
            matrix = delta[metric].unstack("scenario")
            scopes = [("all", matrix)]
            if metric in PRIMARY:
                scopes.extend((scene, matrix[[scene]]) for scene in matrix.columns)
            for scope, values in scopes:
                diff = values.to_numpy(dtype=float)
                low, high = bootstrap_ci(diff.mean(axis=1))
                row = dict(algorithm="BARA-full", baseline=baseline, scenario=scope,
                           metric=metric, n=diff.size, n_seeds=len(diff),
                           difference=diff.mean(), ci_low=low, ci_high=high)
                if metric in PRIMARY:
                    x, y = int((diff > 0).sum()), int((diff < 0).sum())
                    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
                    row.update(full_only=x, baseline_only=y, mcnemar_p=p)
                    if scope == "all":
                        row["seed_swap_p"] = _seed_swap_p(diff.sum(axis=1))
                rows.append(row)
    result = pd.DataFrame(rows)
    if not result.empty:
        family = (result.scenario == "all") & result.metric.isin(PRIMARY)
        for test in ("mcnemar", "seed_swap"):
            result.loc[family, test + "_holm_p"] = holm(result.loc[family, test + "_p"])
    return result
