"""Headless plots for benchmark episode and summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _summary_frame(data, group_cols=("scenario", "algorithm"), metric="success_rate"):
    import pandas as pd

    frame = data.copy() if hasattr(data, "copy") else pd.DataFrame(data)
    if f"{metric}_mean" in frame:
        return frame
    if metric == "success_rate" and "reached" in frame:
        from .statistics import summarize_dataframe
        return summarize_dataframe(frame, group_cols=group_cols, metric_columns=[])
    if "algorithm" in frame and "scenario" in frame:
        from .statistics import summarize_dataframe
        return summarize_dataframe(frame, group_cols=group_cols)
    return frame


def plot_benchmark(
    data,
    output: str | Path,
    *,
    metric: str = "success_rate",
    title: str = "Phase 5 benchmark",
    scenario_order: Sequence[str] | None = None,
    algorithm_order: Sequence[str] | None = None,
    ylabel: str | None = None,
):
    """Save a scenario-by-planner error-bar comparison plot."""
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = _summary_frame(data, metric=metric)
    mean_col = f"{metric}_mean" if f"{metric}_mean" in frame else metric
    low_col, high_col = f"{metric}_ci_low", f"{metric}_ci_high"
    if mean_col not in frame:
        raise ValueError(f"metric {metric!r} is missing from data")
    scenarios = list(scenario_order or frame["scenario"].drop_duplicates())
    algorithms = list(algorithm_order or frame["algorithm"].drop_duplicates())
    x = np.arange(len(scenarios), dtype=float)
    width = 0.82 / max(1, len(algorithms))
    fig, ax = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
    for i, algorithm in enumerate(algorithms):
        values, lows, highs = [], [], []
        for scenario in scenarios:
            row = frame[(frame["scenario"] == scenario) & (frame["algorithm"] == algorithm)]
            if row.empty:
                values.append(np.nan)
                lows.append(0.0)
                highs.append(0.0)
                continue
            value = float(row.iloc[0][mean_col])
            values.append(value)
            lows.append(max(0.0, value - float(row.iloc[0][low_col])) if low_col in row else 0.0)
            highs.append(max(0.0, float(row.iloc[0][high_col]) - value) if high_col in row else 0.0)
        ax.errorbar(x + (i - (len(algorithms) - 1) / 2) * width, values,
                    yerr=np.asarray([lows, highs]), fmt="o", capsize=3, lw=1.5,
                    label=algorithm)
    ax.set_xticks(x, scenarios)
    ax.set_ylabel(ylabel or metric.replace("_", " "))
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=min(4, len(algorithms)))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_metric_grid(
    episodes,
    output: str | Path,
    *,
    metrics: Sequence[str] = ("success_rate", "path_length_m", "min_clearance_m", "planning_time_mean_ms"),
    title: str = "Phase 5 benchmark metrics",
):
    """Save a compact four-panel summary figure."""
    import matplotlib.pyplot as plt
    from .statistics import summarize_dataframe

    numeric = [m for m in metrics if m in episodes and m not in {"success_rate", "collision_rate"}]
    summary = summarize_dataframe(episodes, metric_columns=numeric)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    scenarios = list(summary["scenario"].drop_duplicates())
    algorithms = list(summary["algorithm"].drop_duplicates())
    x = np.arange(len(scenarios), dtype=float)
    width = 0.82 / max(1, len(algorithms))
    for ax, metric in zip(axes.flat, metrics):
        mean_col = f"{metric}_mean" if f"{metric}_mean" in summary else metric
        low_col, high_col = f"{metric}_ci_low", f"{metric}_ci_high"
        if mean_col not in summary:
            ax.set_visible(False)
            continue
        for i, algorithm in enumerate(algorithms):
            values, lows, highs = [], [], []
            for scenario in scenarios:
                row = summary[(summary.scenario == scenario) & (summary.algorithm == algorithm)]
                if row.empty:
                    values.append(np.nan)
                    lows.append(0.0)
                    highs.append(0.0)
                    continue
                value = float(row.iloc[0][mean_col])
                values.append(value)
                lows.append(max(0.0, value - float(row.iloc[0][low_col])) if low_col in row else 0.0)
                highs.append(max(0.0, float(row.iloc[0][high_col]) - value) if high_col in row else 0.0)
            ax.errorbar(x + (i - (len(algorithms) - 1) / 2) * width, values,
                        yerr=np.asarray([lows, highs]), fmt="o", capsize=2, label=algorithm)
        ax.set_title(metric.replace("_", " "))
        ax.set_xticks(x, scenarios)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=4, fontsize=9)
    fig.suptitle(title, weight="bold")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def save_comparison_plot(*args, **kwargs):
    return plot_benchmark(*args, **kwargs)


__all__ = ["plot_benchmark", "plot_metric_grid", "save_comparison_plot"]
