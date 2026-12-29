"""Canonical scenario and planner names for Phase 5 experiments."""

from __future__ import annotations

SCENARIO_NAMES = ("A", "B", "C", "D", "E", "F")
SCENARIO_ALIASES = {
    "a": "A", "open": "A",
    "b": "B", "dense": "B",
    "c": "C", "dynamic": "C",
    "d": "D", "uncertain": "D",
    "e": "E", "local_minima": "E", "local-minima": "E",
    "f": "F", "mixed": "F",
}
ALGORITHM_NAMES = (
    "DWA", "MPPI", "RiskMPPI", "AdaptiveMPPI", "DRPAMPPI",
    "BARA-budget", "BARA-full",
)
# Explicit opt-ins only. Keep the phase-eight ordering above unchanged.
NARROW_VARIANTS = {
    "BARA-Lite": dict(narrow_guidance=False, narrow_barrier=False),
    "Lite-Barrier": dict(narrow_guidance=False, narrow_barrier=True),
    "Lite-Guide": dict(narrow_guidance=True, narrow_barrier=False),
    "BARA-Narrow": dict(narrow_guidance=True, narrow_barrier=True),
}
LITE_DISABLED = {
    "Lite-NoRisk": "risk_budget_enabled",
    "Lite-NoExplore": "adaptive_exploration",
    "Lite-NoEscape": "escape_enabled",
}
ALGORITHM_ALIASES = {
    **{name.lower(): name for name in LITE_DISABLED},
    "dwa": "DWA",
    "mppi": "MPPI", "standard_mppi": "MPPI",
    "riskmppi": "RiskMPPI", "risk_mppi": "RiskMPPI", "risk-aware": "RiskMPPI",
    "adaptivemppi": "AdaptiveMPPI", "adaptive_mppi": "AdaptiveMPPI",
    "drpampi": "DRPAMPPI", "drpa_mppi": "DRPAMPPI",
    **{name.lower(): name for name in NARROW_VARIANTS},
    "drpa-risk64": "DRPA-Risk64",
    "bara": "BARA-budget", "bara-budget": "BARA-budget", "bara_budget": "BARA-budget",
    "bara-full": "BARA-full", "bara_full": "BARA-full", "full": "BARA-full",
}


def canonical_scenario(value: str) -> str:
    key = str(value).strip()
    if key.upper() in SCENARIO_NAMES:
        return key.upper()
    try:
        return SCENARIO_ALIASES[key.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {value!r}") from exc


def canonical_algorithm(value: str) -> str:
    key = str(value).strip()
    for name in ALGORITHM_NAMES:
        if key.lower() == name.lower():
            return name
    try:
        return ALGORITHM_ALIASES[key.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown algorithm {value!r}") from exc


def resolve_scenarios(values) -> tuple[str, ...]:
    if values is None:
        return SCENARIO_NAMES
    result = tuple(dict.fromkeys(canonical_scenario(v) for v in values))
    if not result:
        raise ValueError("at least one scenario is required")
    return result


def resolve_algorithms(values) -> tuple[str, ...]:
    if values is None:
        return ALGORITHM_NAMES
    result = tuple(dict.fromkeys(canonical_algorithm(v) for v in values))
    if not result:
        raise ValueError("at least one algorithm is required")
    return result


__all__ = [
    "SCENARIO_NAMES", "ALGORITHM_NAMES", "canonical_scenario", "canonical_algorithm",
    "resolve_scenarios", "resolve_algorithms",
]
