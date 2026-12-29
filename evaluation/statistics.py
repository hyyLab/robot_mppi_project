"""Statistical summaries for paired benchmark episodes.

Bootstrap resampling is deterministic by default.  Success and collision
proportions use Wilson intervals.  Pairwise tests are paired by scenario and
seed, and no multiple-comparison correction is applied.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from math import sqrt
from typing import Any
import warnings

import numpy as np
from scipy.stats import beta, norm, wilcoxon


DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 5000


def _array(values: Iterable[float]) -> np.ndarray:
    x = np.asarray(list(values), dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if not len(x):
        raise ValueError("at least one finite observation is required")
    return x


def bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap interval with fixed, reproducible resampling."""
    x = _array(values)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(x), size=(int(n_resamples), len(x)))
    if statistic is np.mean:
        estimates = x[indices].mean(axis=1)
    else:
        estimates = np.asarray([statistic(x[row]) for row in indices], dtype=float)
    alpha = (1 - confidence) / 2
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))


def summarize_values(
    values: Iterable[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Return n, mean, sample standard deviation and bootstrap CI."""
    x = _array(values)
    lower, upper = bootstrap_ci(x, confidence=confidence, n_resamples=n_resamples, seed=seed)
    return {
        "n": int(len(x)), "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "ci_low": lower, "ci_high": upper,
    }


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials < 1 or successes < 0 or successes > trials:
        raise ValueError("successes and trials must define a valid binomial sample")
    z = float(norm.ppf(0.5 + confidence / 2))
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion_ci(values: Iterable[float | bool], confidence: float = 0.95) -> tuple[float, float]:
    x = np.asarray(list(values), dtype=float).reshape(-1)
    if len(x) == 0 or not np.isin(x, (0.0, 1.0)).all():
        raise ValueError("proportion values must be binary")
    return wilson_interval(int(x.sum()), len(x), confidence)


def clopper_pearson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval, provided for reports that prefer CP to Wilson."""
    if trials < 1 or successes < 0 or successes > trials:
        raise ValueError("successes and trials must define a valid binomial sample")
    alpha = 1 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lower, upper


def paired_bootstrap_ci(
    first: Iterable[float], second: Iterable[float], *,
    confidence: float = 0.95, n_resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Bootstrap the paired difference first minus second."""
    a, b = _array(first), _array(second)
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    differences = a - b
    lower, upper = bootstrap_ci(differences, confidence=confidence,
                                n_resamples=n_resamples, seed=seed)
    return {"n": int(len(differences)), "difference": float(np.mean(differences)),
            "mean": float(np.mean(differences)), "ci_low": lower, "ci_high": upper}


def paired_compare(
    first: Sequence[float], second: Sequence[float], *,
    confidence: float = 0.95, n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED, test: str = "bootstrap",
) -> dict[str, Any]:
    """Paired bootstrap CI and optional Wilcoxon signed-rank p-value."""
    result: dict[str, Any] = paired_bootstrap_ci(first, second, confidence=confidence,
                                                  n_resamples=n_resamples, seed=seed)
    if test.lower() in {"wilcoxon", "both"}:
        diff = _array(first) - _array(second)
        if not np.any(diff):
            # No nonzero ranks. SciPy versions disagree on how to report this.
            result.update(wilcoxon_statistic=np.nan, p_value=np.nan)
            return result
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                stat = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="auto")
            result.update({"wilcoxon_statistic": float(stat.statistic), "p_value": float(stat.pvalue)})
        except ValueError:
            result.update({"wilcoxon_statistic": np.nan, "p_value": np.nan})
    return result


def _metric_names(data, metric_columns):
    if metric_columns is not None:
        return tuple(metric_columns)
    excluded = {"scenario", "seed", "algorithm", "planner", "outcome", "variant"}
    return tuple(c for c in data.columns if c not in excluded and np.issubdtype(data[c].dtype, np.number))


def summarize_dataframe(
    data,
    *,
    group_cols: Sequence[str] = ("scenario", "algorithm"),
    metric_columns: Sequence[str] | None = None,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
):
    """Aggregate episode rows and attach mean/std/bootstrap CI columns."""
    import pandas as pd

    frame = data.copy() if hasattr(data, "copy") else pd.DataFrame(data)
    metrics = list(_metric_names(frame, metric_columns))
    rows: list[dict[str, Any]] = []
    for group_key, group in frame.groupby(list(group_cols), dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(group_cols, group_key))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            stats = summarize_values(values, confidence=confidence, n_resamples=n_resamples,
                                     seed=seed)
            row[f"{metric}_mean"], row[f"{metric}_std"] = stats["mean"], stats["std"]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = stats["ci_low"], stats["ci_high"]
        for name, key in (("success", "reached"), ("collision", "collision")):
            if key in group:
                values = pd.to_numeric(group[key], errors="coerce").dropna().to_numpy()
                if len(values):
                    low, high = proportion_ci(values, confidence)
                    row[f"{name}_rate"] = float(np.mean(values))
                    row[f"{name}_rate_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                row[f"{name}_rate_ci_low"], row[f"{name}_rate_ci_high"] = low, high
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparisons(
    episodes,
    *,
    baseline: str = "MPPI",
    algorithms: Sequence[str] | None = None,
    metrics: Sequence[str] = ("reached", "collision", "path_length_m", "task_completion_time_s",
                              "min_clearance_m", "planning_time_mean_ms"),
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
):
    """Compare each planner to baseline within identical scenario and seed pairs."""
    import pandas as pd

    frame = episodes.copy() if hasattr(episodes, "copy") else pd.DataFrame(episodes)
    planner_col = "algorithm" if "algorithm" in frame else "planner"
    choices = list(algorithms or sorted(set(frame[planner_col]) - {baseline}))
    rows: list[dict[str, Any]] = []
    keys = [c for c in ("scenario", "seed") if c in frame]
    if not keys:
        keys = ["seed"] if "seed" in frame else []
    for algorithm in choices:
        left = frame[frame[planner_col] == algorithm].set_index(keys)
        right = frame[frame[planner_col] == baseline].set_index(keys)
        common = left.index.intersection(right.index)
        for metric in metrics:
            if metric not in left or metric not in right or not len(common):
                continue
            a = pd.to_numeric(left.loc[common, metric], errors="coerce")
            b = pd.to_numeric(right.loc[common, metric], errors="coerce")
            valid = a.notna() & b.notna()
            if not valid.any():
                continue
            result = paired_compare(a[valid], b[valid], confidence=confidence,
                                    n_resamples=n_resamples, seed=seed, test="wilcoxon")
            rows.append({"algorithm": algorithm, "baseline": baseline, "metric": metric,
                         "scenario": "all", "multiple_comparison_correction": "none", **result})
    return pd.DataFrame(rows)


# Short aliases used by notebooks and external callers.
summarize = summarize_values
bootstrap_interval = bootstrap_ci
paired_bootstrap = paired_bootstrap_ci
wilson_ci = wilson_interval

__all__ = [
    "bootstrap_ci", "bootstrap_interval", "summarize_values", "summarize",
    "wilson_interval", "wilson_ci", "proportion_ci", "clopper_pearson_interval",
    "paired_bootstrap_ci", "paired_bootstrap", "paired_compare", "summarize_dataframe",
    "paired_comparisons", "DEFAULT_RESAMPLES", "DEFAULT_SEED",
]
