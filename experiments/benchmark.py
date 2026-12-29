"""Command-line batch benchmark runner with resumable episode records.

Example:
    python -m experiments.benchmark --all --seeds 30 --out results/phase5_benchmark
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from environment.simulator import Simulator
from evaluation.continuous_collision import continuous_collision_metrics
from evaluation.metrics import evaluate_episode
from evaluation.statistics import paired_comparisons, summarize_dataframe
from evaluation.validation import AUDIT, clustered_comparisons, clustered_rates
from evaluation.visualization import plot_metric_grid
from scripts.phase3_validate import build_planner, load_config as load_default_config
from scripts.phase4_validate import braking_action

from .scenarios import (
    ALGORITHM_NAMES, SCENARIO_NAMES, canonical_algorithm, canonical_scenario,
    resolve_algorithms, resolve_scenarios,
)


BENCHMARK_METRICS = (
    "path_length_m", "task_completion_time_s", "mean_speed_m_s", "min_clearance_m",
    "actual_collision_count", "mean_predicted_probability", "fraction_over_threshold",
    "delta_v_mean", "delta_w_mean", "control_acceleration_mean", "curvature_change_mean",
    "planning_time_mean_ms", "planning_time_p95_ms", "planning_time_max_ms",
    "samples_per_update_mean", "risk_evaluations", "episode_wall_s",
)


def _deep_update(base: dict, update: dict) -> dict:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict:
    """Load default parameters and overlay the independent benchmark config."""
    cfg = load_default_config()
    path = Path(path) if path else ROOT / "config" / "benchmark.yaml"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            overlay = yaml.safe_load(handle) or {}
        for key in ("seeds", "scenarios", "algorithms"):
            overlay.pop(key, None)
        cfg = _deep_update(cfg, overlay)
    return cfg


def benchmark_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "benchmark.yaml"
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def planner_config(cfg: dict, algorithm: str) -> tuple[str, dict]:
    """Return a copied config with the requested ablation switches."""
    local = deepcopy(cfg)
    bara = dict(local.get("bara", {}))
    if algorithm == "BARA-budget":
        bara.update(risk_budget_enabled=True, adaptive_exploration=False, escape_enabled=False)
        local["bara"] = bara
        return "BARA-MPPI", local
    if algorithm == "BARA-full":
        bara.update(risk_budget_enabled=True, adaptive_exploration=True, escape_enabled=True)
        local["bara"] = bara
        return "BARA-MPPI", local
    return algorithm, local


def run_episode(
    scenario: str, seed: int, algorithm: str, cfg: dict, *,
    deadline_ms: float | None = None, trace: bool = False,
    on_step: Callable | None = None,
) -> dict[str, Any]:
    """Run native by default. Deadline or trace=True includes per-step actions.

    Only plan() is timed. As in phase four, late calls finish and update planner
    state, but the simulator receives one feasible braking step instead.
    Optional observers receive the planner and both executed frames after timing.
    """
    if deadline_ms is not None and (not np.isfinite(deadline_ms) or deadline_ms <= 0):
        raise ValueError("deadline_ms must be positive and finite")
    scenario = canonical_scenario(scenario)
    algorithm = canonical_algorithm(algorithm)
    planner_name, local = planner_config(cfg, algorithm)
    started = perf_counter()
    planner = build_planner(planner_name, seed, local)
    sim = Simulator(
        scenario, robot_params=planner.params, **local["simulation"]
    )
    obs, done, info = sim.reset(seed)
    timings_ms: list[float] = []
    diagnostics = []
    risk_samples: list[float] = []
    risk_times_ms: list[float] = []
    actions = []
    misses = 0
    while not done:
        tic = perf_counter_ns()
        command, debug = planner.plan(obs)
        elapsed_ms = (perf_counter_ns() - tic) / 1_000_000
        timings_ms.append(elapsed_ms)
        diagnostics.append(debug)
        step_samples = getattr(planner, "last_step_samples", np.empty(0, dtype=int))
        risk_samples.append(float(np.mean(step_samples)) if len(step_samples) else float(debug.num_samples))
        candidate = getattr(planner, "last_risk_result", None)
        output = getattr(planner, "last_output_risk_result", None)
        risk_times_ms.append(float(getattr(candidate, "elapsed_ms", 0.0)) +
                             float(getattr(output, "elapsed_ms", 0.0)))
        late = deadline_ms is not None and elapsed_ms > deadline_ms
        applied = braking_action(obs, planner) if late else command
        previous = obs
        obs, done, info = sim.step(applied)
        if on_step is not None:
            on_step(planner, previous, obs)
        if trace or deadline_ms is not None:
            misses += int(late)
            actions.append({
                "step": len(timings_ms), "planning_ms": elapsed_ms,
                "source": "brake" if late else "plan",
                "planned_v": float(command[0]), "planned_w": float(command[1]),
                "executed_v": obs.robot.v, "executed_w": obs.robot.w,
            })
            if trace:
                actions[-1].update(risk_evaluations=debug.risk_evaluations,
                                   predicted_probability=debug.predicted_collision_probability,
                                   predicted_gap=debug.predicted_min_clearance)
    wall = perf_counter() - started
    row = evaluate_episode(
        sim.trajectory, info, diagnostics, dt=sim.dt, robot_radius=planner.params.radius,
        plan_times_ms=timings_ms, wall_time_s=wall,
        risk_threshold=float(local["risk"]["collision_threshold"]),
    )
    row.update(continuous_collision_metrics(
        sim.trajectory, dt=sim.dt, robot_radius=planner.params.radius,
    ))
    row.update({
        "scenario": scenario, "seed": int(seed), "algorithm": algorithm,
        "risk_samples_per_update_mean": float(np.mean(risk_samples)) if risk_samples else 0.0,
        "risk_time_mean_ms": float(np.mean(risk_times_ms)) if risk_times_ms else 0.0,
        "risk_time_p95_ms": float(np.percentile(risk_times_ms, 95)) if risk_times_ms else 0.0,
        "risk_time_max_ms": float(np.max(risk_times_ms)) if risk_times_ms else 0.0,
        "config_num_samples": int(getattr(planner, "num_samples", getattr(planner, "v_samples", 0) * getattr(planner, "w_samples", 0))),
        "config_horizon": int(getattr(planner, "horizon", local["mppi"]["horizon"])),
        "config_mc_checkpoints": "/".join(str(x) for x in getattr(
            getattr(planner, "risk_evaluator", None), "checkpoints", ())),
    })
    if deadline_ms is not None:
        row.update({
            "deadline_ms": deadline_ms, "deadline_misses": misses,
            "miss_rate": misses / len(actions) if actions else 0.0,
            "brake_actions": misses, "plan_actions": len(actions) - misses,
        })
    if trace or deadline_ms is not None:
        row["actions"] = actions
    return row


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    frame = pd.read_csv(path, float_precision="round_trip")
    return frame.replace({np.nan: None}).to_dict("records")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # A cancelled write must leave the last complete checkpoint usable.
    temporary = path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding="utf-8")
    # A concurrent reader on Windows can briefly block the atomic rename.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * 2**attempt)


def _prefix(out: Path) -> str:
    """Preserve legacy names for existing checkpoints and custom smoke runs."""
    return "phase7_benchmark" if out.name == "phase7_benchmark" else "phase5_benchmark"


def _write_episode_file(out: Path, rows: list[dict[str, Any]]) -> None:
    """Persist raw episode rows without recomputing expensive statistics."""
    _write_rows(out / f"{_prefix(out)}_episodes.csv", rows)


def _legacy_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    # Keep the original MPPI comparisons and report full minus each other
    # baseline directly. Subtracting two CIs would lose the seed pairing.
    comparisons = [paired_comparisons(frame, baseline="MPPI")]
    if "BARA-full" in set(frame["algorithm"]):
        for baseline in sorted(set(frame["algorithm"]) - {"MPPI", "BARA-full"}):
            comparisons.append(paired_comparisons(
                frame, baseline=baseline, algorithms=("BARA-full",),
            ))
    return pd.concat(comparisons, ignore_index=True)


def _write_outputs(out: Path, rows: list[dict[str, Any]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    prefix = _prefix(out)
    frame = pd.DataFrame(rows)
    validation = prefix == "phase7_benchmark"
    tables = ["episodes", "summary", "paired", "failures"]
    metrics = BENCHMARK_METRICS
    if validation:
        # Restarting a multi-scene command can revisit complete scenes before
        # the interrupted one. Never pool a partial seed block.
        keys = ["scenario", "seed", "algorithm"]
        if frame.duplicated(keys).any():
            raise ValueError("duplicate episode key")
        if len(frame) != int(frame[keys].nunique().prod()):
            print("Deferring validation tables until seed blocks are complete.")
            return
        metrics += ("continuous_min_clearance_m",)
        rates = clustered_rates(frame)
        rates.to_csv(out / f"{prefix}_overall.csv", index=False)
        tables.append("overall")
        paired = clustered_comparisons(frame) if "BARA-full" in set(frame.algorithm) else pd.DataFrame()
    else:
        paired = _legacy_comparisons(frame)
    summary = summarize_dataframe(frame, metric_columns=metrics)
    if validation:
        counts = frame.groupby(["scenario", "algorithm"])[
            ["reached", "timeout", "discrete_collision", *AUDIT]
        ].sum().add_suffix("_count")
        summary = summary.join(counts, on=["scenario", "algorithm"])
    summary.to_csv(out / f"{prefix}_summary.csv", index=False, encoding="utf-8")
    paired.to_csv(out / f"{prefix}_paired.csv", index=False, encoding="utf-8")
    failures = frame[frame["outcome"] != "reached"].copy()
    failure_columns = [c for c in (
        "scenario", "seed", "algorithm", "outcome", "steps", "path_length_m",
        "min_clearance_m", "mean_predicted_probability", "planning_time_mean_ms",
    ) if c in failures]
    if validation:
        failure_columns.extend(["discrete_collision", *AUDIT, "continuous_min_clearance_m",
                                "continuous_min_time_s", "crossing_time_s",
                                "crossing_min_clearance_m", "crossing_obstacle_index"])
    failures[failure_columns].to_csv(out / f"{prefix}_failures.csv", index=False, encoding="utf-8")
    title = "Phase 7 independent seeds" if validation else "Phase 5 benchmark metrics"
    plot_metric_grid(frame, out / f"{prefix}.png", title=title)
    # The nested directory owns checkpoint state. Mirror only named benchmarks.
    if out.name == prefix:
        for name in [f"{prefix}_{table}.csv" for table in tables] + [f"{prefix}.png"]:
            (out.parent / name).write_bytes((out / name).read_bytes())


def run_benchmark(
    cfg: dict | None = None,
    *,
    scenarios=SCENARIO_NAMES,
    algorithms=ALGORITHM_NAMES,
    seeds=range(30),
    out: str | Path = ROOT / "results" / "phase5_benchmark",
) -> list[dict[str, Any]]:
    cfg = deepcopy(cfg or load_config())
    scenarios = resolve_scenarios(scenarios)
    algorithms = resolve_algorithms(algorithms)
    seeds = tuple(int(s) for s in seeds)
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be nonnegative")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "benchmark_config_snapshot.yaml"
    if not snapshot.exists():
        with snapshot.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
    elif yaml.safe_load(snapshot.read_text(encoding="utf-8")) != cfg:
        raise ValueError("benchmark configuration differs from checkpoint, use another --out")
    episode_path = out / f"{_prefix(out)}_episodes.csv"
    rows = _read_rows(episode_path)
    completed = {(str(r["scenario"]), int(r["seed"]), str(r["algorithm"])) for r in rows}
    for scenario in scenarios:
        for seed in seeds:
            for algorithm in algorithms:
                key = (scenario, seed, algorithm)
                if key in completed:
                    print("skip", *key, flush=True)
                    continue
                row = run_episode(scenario, seed, algorithm, cfg)
                rows.append(row)
                completed.add(key)
                _write_episode_file(out, rows)
                print(scenario, seed, algorithm, row["outcome"], row["steps"], flush=True)
        _write_outputs(out, rows)
    return rows


def _seed_values(args, default=30) -> tuple[int, ...]:
    if args.seed_values:
        return tuple(args.seed_values)
    values = args.seeds or ([default] if isinstance(default, int) else default)
    return tuple(range(values[0])) if len(values) == 1 else tuple(values)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="run all six scenes and seven planners")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="one value means seeds range(value), multiple values are explicit seeds")
    parser.add_argument("--seed-values", nargs="+", type=int)
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--algorithms", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase5_benchmark")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    config_file = args.config or ROOT / "config" / "benchmark.yaml"
    cfg = load_config(config_file)
    bench = benchmark_config(config_file) if config_file.exists() else {}
    scenarios = args.scenarios or (SCENARIO_NAMES if args.all else bench.get("scenarios", SCENARIO_NAMES))
    algorithms = args.algorithms or (ALGORITHM_NAMES if args.all else bench.get("algorithms", ALGORITHM_NAMES))
    run_benchmark(cfg, scenarios=scenarios, algorithms=algorithms,
                  seeds=_seed_values(args, bench.get("seeds", 30)), out=args.out)


if __name__ == "__main__":
    main()
