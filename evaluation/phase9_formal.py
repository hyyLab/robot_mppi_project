"""Frozen phase 9.5 design and separate paired tests for each historical batch."""

import pandas as pd

from .phase9_ablation import comparisons as _paired_comparisons


BASELINES = ("MPPI", "RiskMPPI", "DRPAMPPI", "BARA-full", "DRPA-Risk64", "BARA-Lite")
ALGORITHMS = (*BASELINES, "Lite-Guide")
PAIRS = [["Lite-Guide", name] for name in BASELINES]
BATCHES = {"first": tuple(range(30)), "second": tuple(range(1000, 1030))}


def comparisons(episodes):
    """Compare Lite-Guide minus each baseline for one or both complete batches.

    Reuse the 9.4 two-sided tests and 5,000-draw seed bootstrap. Each call
    adjusts the pooled arrival and discrete collision tests across both modes
    and all six comparisons (24 tests per method). Drop exploratory B/E rows.
    """
    if episodes.empty or not episodes.batch.isin(BATCHES).all():
        raise ValueError("expected first or second historical batch")
    results = []
    for batch, frame in episodes.groupby("batch", observed=True, sort=True):
        # A balanced subset could otherwise pass the paired design checks.
        if (set(frame.seed) != set(BATCHES[batch]) or set(frame.scenario) != set("ABCDEF")
                or set(frame.algorithm) != set(ALGORITHMS)):
            raise ValueError(f"incomplete or unexpected formal design for {batch}")
        table = _paired_comparisons(frame, PAIRS)
        pooled = table.loc[table.scenario == "all"].copy()
        pooled.insert(0, "batch", batch)
        results.append(pooled)
    return pd.concat(results, ignore_index=True)
