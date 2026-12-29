"""Closed-loop phase-four budget ablation.

Run from the repository root with ``python -m scripts.phase4_validate``.
The native mode scores each strategy with its own adaptive budget.  The
wall-clock mode uses the same planner and replaces a late plan with one
feasible braking action.  A 1,024-world output-plan evaluation is diagnostic
only and never feeds back into control.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from algorithms.bara_mppi import BARAMPPI, STRATEGIES
from algorithms.base import Planner
from environment.simulator import Simulator
from risk.adaptive_mc import AdaptiveMCEvaluator
from scripts.phase3_validate import build_planner


SCENES = ("A", "C")
DEFAULT_SEEDS = (0, 1, 2)


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))


def braking_action(obs, planner: Planner) -> tuple[float, float]:
    """One feasible step toward zero velocity for a late planning call."""
    dt = planner.dt
    v = np.sign(obs.robot.v) * max(0.0, abs(obs.robot.v) - planner.params.max_acc_v * dt)
    w = np.sign(obs.robot.w) * max(0.0, abs(obs.robot.w) - planner.params.max_acc_w * dt)
    return float(v), float(w)


def _reference_probability(planner: BARAMPPI, obs, seed_key: tuple[int, ...]) -> tuple[float, float, float]:
    """Return high-budget p, fixed-384 p, and high-budget elapsed time."""
    if planner.last_plan_xy is None:
        return 0.0, 0.0, 0.0
    common = dict(
        threshold=planner.collision_threshold,
        confidence=planner.risk_evaluator.confidence,
        velocity_sigma=planner.velocity_sigma,
    )
    high = AdaptiveMCEvaluator(
        **common, checkpoints=(1024,), rng=np.random.default_rng((*seed_key, 9001))
    )
    tic = perf_counter()
    high_result = high.evaluate(
        planner.last_plan_xy, obs.obstacles, dt=planner.dt, radius=planner.params.radius,
        strategy="uniform", geometry=False,
    )
    high_ms = (perf_counter() - tic) * 1000
    fixed = AdaptiveMCEvaluator(
        **common, checkpoints=(384,), rng=np.random.default_rng((*seed_key, 9002))
    )
    fixed_result = fixed.evaluate(
        planner.last_plan_xy, obs.obstacles, dt=planner.dt, radius=planner.params.radius,
        strategy="uniform", geometry=False,
    )
    return float(high_result.probability[0]), float(fixed_result.probability[0]), high_ms


def run_episode(
    scene: str,
    seed: int,
    strategy: str,
    mode: str,
    cfg: dict,
    *,
    wall_budget_ms: float | None,
) -> dict:
    planner = build_planner("BARA-MPPI", seed, {**cfg, "bara": {**cfg.get("bara", {}),
                           "budget_strategy": strategy}})
    sim = Simulator(scene, robot_params=planner.params, **cfg["simulation"])
    obs, done, info = sim.reset(seed)
    planning_ms, risk_ms, samples, evaluations = [], [], [], []
    errors, fixed_errors, coverages, unresolved = [], [], [], []
    fallback_count = 0
    reference_ms = []
    while not done:
        tic = perf_counter()
        command, debug = planner.plan(obs)
        elapsed = (perf_counter() - tic) * 1000
        planning_ms.append(elapsed)
        candidate = planner.last_risk_result
        output = planner.last_output_risk_result
        samples.append(float(np.mean(candidate.samples)) if candidate is not None else 0.0)
        evaluations.append(debug.risk_evaluations)
        risk_ms.append((candidate.elapsed_ms if candidate else 0.0) +
                       (output.elapsed_ms if output else 0.0))
        unresolved.append(candidate.unresolved_fraction if candidate else 0.0)

        truth, fixed, ref_ms = _reference_probability(
            planner, obs, (seed, SCENES.index(scene), len(planning_ms))
        )
        reference_ms.append(ref_ms)
        estimate = output.estimates[0] if output is not None else None
        estimate_p = estimate.probability if estimate else 0.0
        errors.append(abs(estimate_p - truth))
        fixed_errors.append(abs(fixed - truth))
        coverages.append(float(estimate is not None and estimate.lower <= truth <= estimate.upper))

        if mode == "wall_clock" and wall_budget_ms is not None and elapsed > wall_budget_ms:
            command = braking_action(obs, planner)
            fallback_count += 1
        obs, done, info = sim.step(command)

    frames = sim.trajectory
    path = np.asarray([(frame.robot.x, frame.robot.y) for frame in frames], dtype=float)
    path_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
    min_clearance = min(
        (np.hypot(frame.robot.x - obj.x, frame.robot.y - obj.y)
         - (planner.params.radius + obj.radius)
         for frame in frames for obj in frame.obstacles),
        default=np.inf,
    )
    outcome = next(key for key, value in info.items() if value)
    return {
        "scenario": scene, "seed": seed, "strategy": strategy, "mode": mode,
        "num_candidates": planner.num_samples, "horizon": planner.horizon,
        "operational_max_samples": planner.risk_evaluator.checkpoints[-1],
        "outcome": outcome, "reached": int(info["reached"]),
        "collision": int(info["collision"]), "timeout": int(info["timeout"]),
        "steps": len(planning_ms), "path_length_m": path_length,
        "min_clearance_m": min_clearance,
        "risk_evaluations_total": int(np.sum(evaluations)),
        "risk_evaluations_per_step": float(np.mean(evaluations)) if evaluations else 0.0,
        "avg_samples_per_trajectory": float(np.mean(samples)) if samples else 0.0,
        "risk_error_mae_vs_1024": float(np.mean(errors)) if errors else 0.0,
        "same_sample_384_error_mae": float(np.mean(fixed_errors)) if fixed_errors else 0.0,
        "ci_coverage_vs_1024": float(np.mean(coverages)) if coverages else 0.0,
        "undetermined_fraction": float(np.mean(unresolved)) if unresolved else 0.0,
        "risk_time_mean_ms": float(np.mean(risk_ms)) if risk_ms else 0.0,
        "risk_time_p95_ms": float(np.percentile(risk_ms, 95)) if risk_ms else 0.0,
        "risk_time_max_ms": float(np.max(risk_ms)) if risk_ms else 0.0,
        "reference_time_mean_ms": float(np.mean(reference_ms)) if reference_ms else 0.0,
        "plan_time_mean_ms": float(np.mean(planning_ms)) if planning_ms else 0.0,
        "plan_time_p95_ms": float(np.percentile(planning_ms, 95)) if planning_ms else 0.0,
        "plan_time_max_ms": float(np.max(planning_ms)) if planning_ms else 0.0,
        "wall_clock_budget_ms": wall_budget_ms if mode == "wall_clock" else "",
        "wall_clock_fallback_actions": fallback_count,
        # The 384 column is a matched sample-count estimator diagnostic.  The
        # executed native strategy is unchanged, so it does not leak oracle
        # information into the control update.
        "same_sample_reference": "uniform_384",
    }


def write_plot(rows: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt

    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK", "Noto Sans SC",
             "SimHei", "DejaVu Sans"]
    with plt.rc_context({"font.sans-serif": fonts, "axes.unicode_minus": False}):
        _draw_budget(rows, output, plt)


def _draw_budget(rows, output, plt):
    from matplotlib.patches import Patch

    # Keep individual bars, but label adjacent native/wall-clock pairs once.
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["scenario"], r["seed"], r["strategy"]), []).append(i)
    ticks = [np.mean(indices) for indices in groups.values()]
    labels = [f"{scene} · {seed}  {strategy}" for scene, seed, strategy in groups]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    fig.suptitle("阶段四 BARA-MPPI 风险预算消融", fontsize=16, weight="bold")
    metrics = (
        ("risk_evaluations_per_step", "风险计算次数 / 步"),
        ("avg_samples_per_trajectory", "平均 MC 样本 / 轨迹"),
        ("risk_error_mae_vs_1024", "风险误差（相对 1,024）"),
        ("risk_time_p95_ms", "风险计算 P95（ms）"),
    )
    for ax, (key, title) in zip(axes.flat, metrics):
        values = [float(r[key]) for r in rows]
        colors = ["#2d7f8e" if r["mode"] == "native" else "#d9822b" for r in rows]
        ax.bar(x, values, color=colors)
        ax.set_title(title)
        ax.set_xticks(ticks, labels, rotation=60, ha="right", fontsize=8)
        ax.margins(x=0.015)
        ax.legend(handles=[Patch(color="#2d7f8e", label="原生预算"),
                           Patch(color="#d9822b", label="墙钟截止")],
                  loc="upper left", frameon=False)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def validate(
    cfg: dict,
    output: Path,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    *,
    wall_budget_ms: float = 8.0,
    num_samples: int = 32,
    horizon: int = 20,
    operational_max: int = 384,
) -> list[dict]:
    # The phase-four ablation keeps candidate count and horizon fixed across
    # all strategies.  A compact 32-by-20 grid keeps the paired closed-loop
    # study reproducible on a CPU, while the separate 1,024-world reference
    # still scores risk-estimation error.  The planner implementation itself
    # retains the full 153-by-40 phase-three defaults.
    cfg = {
        **cfg,
        "mppi": {**cfg["mppi"], "num_samples": num_samples, "horizon": horizon},
        "bara": {**cfg.get("bara", {}), "mc_checkpoints": [128, operational_max]},
    }
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for scene in SCENES:
        for seed in seeds:
            for strategy in STRATEGIES:
                for mode in ("native", "wall_clock"):
                    budget = None if mode == "native" else wall_budget_ms
                    row = run_episode(scene, seed, strategy, mode, cfg,
                                      wall_budget_ms=budget)
                    rows.append(row)
                    print(scene, seed, strategy, mode, row["outcome"],
                          row["steps"], row["risk_evaluations_total"], flush=True)
    path = output / "phase4_budget.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_plot(rows, output / "phase4_budget.png")
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--wall-budget-ms", type=float, default=8.0)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--operational-max", type=int, default=384, choices=(384, 1024))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if args.wall_budget_ms <= 0 or not np.isfinite(args.wall_budget_ms):
        parser.error("--wall-budget-ms must be positive and finite")
    if args.num_samples < 1 or args.horizon < 1:
        parser.error("--num-samples and --horizon must be positive")
    validate(load_config(), args.out, tuple(args.seeds), wall_budget_ms=args.wall_budget_ms,
             num_samples=args.num_samples, horizon=args.horizon,
             operational_max=args.operational_max)


if __name__ == "__main__":
    main()

