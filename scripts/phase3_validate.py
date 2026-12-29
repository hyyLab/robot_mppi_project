"""Paired closed-loop baseline validation. Run python -m scripts.phase3_validate."""

import csv
import sys
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from algorithms.adaptive_mppi import AdaptiveMPPI
from algorithms.base import Planner
from algorithms.drpa_mppi import DRPAMPPI
from algorithms.bara_mppi import BARALite, BARAMPPI
from algorithms.drpa_risk import DRPARisk64
from algorithms.dwa import DWA
from algorithms.mppi import MPPI
from algorithms.risk_mppi import RiskMPPI
from environment.robot import RobotParams
from environment.scenarios import Scenario
from environment.simulator import Observation, Simulator
from experiments.scenarios import LITE_DISABLED, NARROW_VARIANTS


ALGORITHMS = ("DWA", "MPPI", "RiskMPPI")
SCENES = ("A", "C")
SEEDS = (0, 1, 2)


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))


def build_planner(algorithm: str, seed: int, cfg: dict) -> Planner:
    # Distinct stream identifiers separate planning from map/motion generation.
    # The two MPPI variants receive identical control perturbations by step.
    params = RobotParams(**cfg["robot"])
    dt = cfg["simulation"]["dt"]
    rng = np.random.default_rng([seed, 31])
    if algorithm in LITE_DISABLED:
        # Start with the actual Lite implementation and change exactly one
        # outer switch before the first observation or proposal draw.
        planner = build_planner("BARA-Lite", seed, cfg)
        setattr(planner, LITE_DISABLED[algorithm], False)
        return planner
    if algorithm == "DWA":
        return DWA(params, dt, rng, horizon=cfg["mppi"]["horizon"], **cfg["dwa"])
    if algorithm == "MPPI":
        return MPPI(params, dt, rng, **cfg["mppi"])
    if algorithm == "AdaptiveMPPI":
        return AdaptiveMPPI(params, dt, rng, **cfg["mppi"])
    if algorithm == "DRPAMPPI":
        return DRPAMPPI(params, dt, rng, **cfg["mppi"])
    if algorithm == "RiskMPPI":
        return RiskMPPI(params, dt, rng, risk_rng=np.random.default_rng([seed, 32]),
                        **cfg["mppi"], **cfg["risk"])
    if algorithm in NARROW_VARIANTS or algorithm == "DRPA-Risk64":
        # These named variants fix the inner budget independently of RiskMPPI.
        risk = dict(cfg["risk"])
        risk.pop("mc_samples", None)
        cls = DRPARisk64
        if algorithm in NARROW_VARIANTS:
            cls = BARALite
            risk.update(NARROW_VARIANTS[algorithm])
            risk["confidence"] = cfg.get("bara", {}).get("confidence", 0.95)
        return cls(params, dt, rng, risk_rng=np.random.default_rng([seed, 32]),
                   **cfg["mppi"], **risk)
    if algorithm in {"BARA", "BARAMPPI", "BARA-MPPI"}:
        risk = dict(cfg["risk"])
        risk.pop("mc_samples", None)
        bara = dict(cfg.get("bara", {}))
        return BARAMPPI(params, dt, rng, risk_rng=np.random.default_rng([seed, 32]),
                        **cfg["mppi"], **risk, **bara)
    raise ValueError(f"unknown algorithm: {algorithm}")


def run_episode(
    scenario: str | Scenario, seed: int, algorithm: str, cfg: dict
) -> tuple[dict, tuple[Observation, ...]]:
    """Measure plan calls alone. Score real outcomes from the executed prefix."""
    start = perf_counter()
    planner = build_planner(algorithm, seed, cfg)
    sim = Simulator(scenario, robot_params=planner.params, **cfg["simulation"])
    obs, done, info = sim.reset(seed)
    timings, diagnostics = [], []
    while not done:
        tic = perf_counter()
        u, debug = planner.plan(obs)
        timings.append((perf_counter() - tic) * 1000)
        diagnostics.append(debug)
        obs, done, info = sim.step(u)
    wall = perf_counter() - start

    frames = sim.trajectory
    path = np.array([(f.robot.x, f.robot.y) for f in frames])
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    gap = min((hypot(f.robot.x - o.x, f.robot.y - o.y) - (planner.params.radius + o.radius)
               for f in frames for o in f.obstacles), default=np.inf)
    probabilities = [d.predicted_collision_probability for d in diagnostics
                     if d.predicted_collision_probability is not None]
    n = len(timings)
    over = sum(p > cfg["risk"]["collision_threshold"] for p in probabilities)
    row = {
        "scenario": scenario if isinstance(scenario, str) else "custom",
        "seed": seed, "algorithm": algorithm,
        "outcome": next(key for key, value in info.items() if value), **info,
        "steps": n, "sim_time_s": n * sim.dt, "path_length_m": length,
        "mean_speed_m_s": length / (n * sim.dt) if n else None,
        "min_clearance_m": gap,
        "predicted_collision_steps": sum(d.predicted_min_clearance < 0 for d in diagnostics),
        "mean_predicted_probability": np.mean(probabilities) if probabilities else None,
        "max_predicted_probability": max(probabilities, default=None),
        "fraction_over_threshold": over / n if probabilities else None,
        "samples_per_update": diagnostics[0].num_samples if n else 0,
        "risk_evaluations": sum(d.risk_evaluations for d in diagnostics),
        "plan_mean_ms": np.mean(timings) if n else None,
        "plan_p95_ms": np.percentile(timings, 95) if n else None,
        "plan_max_ms": max(timings, default=None),
        "episode_wall_s": wall,
    }
    return row, frames


def draw_validation(rows, histories, output: Path) -> None:
    """Show every executed path, including partial paths from failed episodes."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    ink, muted, grid = "#173043", "#496476", "#d6e1e7"
    red, moving = "#b52134", "#b17020"
    styles = {"DWA": ("#1865ae", "-"), "MPPI": ("#00826d", (0, (5, 2))),
              "RiskMPPI": ("#8d429d", (0, (1.2, 1.3)))}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "DejaVu Sans"]
    with mpl.rc_context({"font.sans-serif": fonts, "text.color": ink, "axes.unicode_minus": False}):
        fig = Figure(figsize=(14, 11), facecolor="#f7f9fb")
        fig.text(0.046, 0.935, "三种规划器的闭环轨迹", weight="bold", size=22)
        outcomes = [sum(r[k] for r in rows) for k in ("reached", "collision", "timeout")]
        fig.text(0.95, 0.938, "到达 {}   /   碰撞 {}   /   超时 {}".format(*outcomes),
                 ha="right", color=ink, weight="bold", size=14)
        fig.text(0.047, 0.896, "同一列使用相同种子。圆盘标出障碍初始位置，细橙线为已执行时段内的障碍中心轨迹。坐标单位为米。",
                 color=muted, size=11)
        handles = [Line2D([], [], color=c, ls=ls, lw=2.5, label=a) for a, (c, ls) in styles.items()]
        for marker, color, name in [("o", ink, "起点"), ("*", "#d79712", "目标"),
                                     ("X", red, "碰撞"), ("s", muted, "超时")]:
            handles.append(Line2D([], [], color=color, ls="none", marker=marker, ms=9, label=name))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.857),
                   ncol=len(handles), frameon=False, fontsize=10.5, handlelength=3)

        for i, scene in enumerate(SCENES):
            for j, seed in enumerate(SEEDS):
                ax = fig.add_axes([0.047 + j * 0.313, 0.568 - i * 0.299, 0.278, 0.236])
                ax.set(xlim=(0, 12), ylim=(0, 8), aspect="equal",
                       xticks=range(0, 13, 2), yticks=range(0, 9, 2))
                ax.set_axisbelow(True)
                ax.grid(color=grid, lw=0.5)
                ax.tick_params(colors=muted, length=0, pad=4, labelsize=8)
                for spine in ax.spines.values():
                    spine.set_color(grid)
                title = "A   空旷" if scene == "A" else "C   动态"
                ax.set_title(f"{title}    /    种子 {seed}", loc="left", fontsize=11,
                             color=ink, weight="bold", pad=7)
                group = [r for r in rows if r["scenario"] == scene and r["seed"] == seed]
                tracks = histories[scene, seed]
                first = tracks[0]
                for k, o in enumerate(first.obstacles):
                    mobile = o.vx or o.vy
                    ax.add_patch(Circle((o.x, o.y), o.radius, lw=0.8,
                                        fc="#fce5c8" if mobile else "#b7c6d0",
                                        ec=moving if mobile else muted))
                    if mobile:
                        ax.plot([f.obstacles[k].x for f in tracks],
                                [f.obstacles[k].y for f in tracks], lw=1, color=moving, alpha=0.8)
                failures = []
                for r in group:
                    name = r["algorithm"]
                    color, ls = styles[name]
                    path = histories[scene, seed, name]
                    ax.plot(*path.T, lw=2.1, color=color, ls=ls)
                    if not r["reached"]:
                        marker, label, c = ("X", "碰撞", red) if r["collision"] else ("s", "超时", muted)
                        ax.plot(*path[-1], marker, ms=10, color=c, mec="white", zorder=6)
                        failures.append(f"{name} {label}")
                if failures:
                    ax.text(0.5, 0.055, "   ".join(failures), transform=ax.transAxes, ha="center",
                            color=red, size=9, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
                ax.plot(first.robot.x, first.robot.y, "o", color=ink, ms=7, zorder=4)
                ax.plot(*first.goal, "*", color="#edae26", ms=14, mec="#876017", mew=0.7, zorder=4)

        xs = (0.047, 0.259, 0.37, 0.51, 0.735, 0.948)
        headers = ("规划器", "A 到达", "C 到达", "到达路径均长 (m)", "规划均值 (ms/步)", "各回合 P95 均值 (ms/步)")
        for line, name in enumerate((None, *ALGORITHMS)):
            y = 0.19 - 0.045 * line
            if name is None:
                cells = headers
            else:
                group = [r for r in rows if r["algorithm"] == name]
                lengths = [r["path_length_m"] for r in group if r["reached"]]
                counts = [sum(r["reached"] for r in group if r["scenario"] == s) for s in SCENES]
                times = [np.mean([r[k] for r in group]) for k in ("plan_mean_ms", "plan_p95_ms")]
                cells = (name, *(f"{v} / {len(SEEDS)}" for v in counts),
                         f"{np.mean(lengths):.2f}" if lengths else "—", *(f"{t:.2f}" for t in times))
            for k, (x, cell) in enumerate(zip(xs, cells)):
                color = muted if name is None else (styles[name][0] if k == 0 else ink)
                fig.text(x, y, cell, ha="right" if k else "left", va="center", color=color,
                         size=10.5 if name is None else 12, weight="bold" if not k else "normal")
            fig.add_artist(Line2D([xs[0], xs[-1]], [y-0.022] * 2, color=grid, lw=0.9))
        fig.savefig(output, dpi=150)


def validate(cfg: dict, output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    rows, histories = [], {}
    for scene in SCENES:
        for seed in SEEDS:
            for algorithm in ALGORITHMS:
                row, frames = run_episode(scene, seed, algorithm, cfg)
                rows.append(row)
                # Save only executed frames. The longest run covers all shorter
                # runs because obstacles move independently of the controls.
                prior = histories.get((scene, seed), ())
                if any(a.obstacles != b.obstacles for a, b in zip(prior, frames)):
                    raise RuntimeError("mismatched obstacle histories in paired runs")
                histories[scene, seed] = max(prior, frames, key=len)
                histories[scene, seed, algorithm] = np.array([(f.robot.x, f.robot.y) for f in frames])
                print(scene, seed, algorithm, row["outcome"], row["steps"], flush=True)
    with (output / "phase3_validation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    draw_validation(rows, histories, output / "phase3_validation.png")


if __name__ == "__main__":
    validate(load_config(), ROOT / "results")
