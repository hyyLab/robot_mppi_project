"""Phase 5 ablation definitions and runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import load_config, run_benchmark
from .scenarios import canonical_scenario


ABLATION_VARIANTS = {
    "A": ("MPPI", {}),
    "B": ("RiskMPPI", {}),
    "C": ("BARA-budget", {}),
    "D": ("AdaptiveMPPI", {}),
    "E": ("DRPAMPPI", {}),
    "F": ("BARA-full", {}),
}
ABLATION_ORDER = tuple(ABLATION_VARIANTS)


def ablation_algorithms(variants=None) -> tuple[str, ...]:
    keys = tuple(variants or ABLATION_ORDER)
    unknown = set(keys) - set(ABLATION_VARIANTS)
    if unknown:
        raise ValueError(f"unknown ablation variants: {sorted(unknown)}")
    return tuple(ABLATION_VARIANTS[key][0] for key in keys)


def run_ablation(
    *,
    scenarios=("A", "B", "C", "D", "E", "F"),
    seeds=range(30),
    variants=None,
    cfg=None,
    out: str | Path = "results/phase5_ablation",
):
    """Run the six task-brief ablations through the same resumable runner."""
    return run_benchmark(
        cfg or load_config(), scenarios=tuple(canonical_scenario(s) for s in scenarios),
        algorithms=ablation_algorithms(variants), seeds=seeds, out=out,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--scenarios", nargs="+", default=["A", "B", "C", "D", "E", "F"])
    parser.add_argument("--variants", nargs="+", choices=ABLATION_ORDER, default=list(ABLATION_ORDER))
    parser.add_argument("--out", type=Path, default=Path("results/phase5_ablation"))
    args = parser.parse_args(argv)
    run_ablation(scenarios=args.scenarios, seeds=range(args.seeds),
                 variants=args.variants, out=args.out)


if __name__ == "__main__":
    main()
