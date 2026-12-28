"""Paired functional checks for phase five. Run python -m scripts.phase5_validate."""

from __future__ import annotations

import argparse
import csv
import sys
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from environment.simulator import Simulator
from scripts.phase3_validate import build_planner, load_config


# All pairs keep the same phase-four threshold budget. Only the named switches vary.
VARIANTS = {
    "budget": (False, False),
    "explore": (True, False),
    "escape": (False, True),
    "full": (True, True),
}
CASES = {
    "E": ("budget", "escape", "full"),
    "B": ("budget", "explore"),
    "D": ("budget", "explore", "full"),
}
SEEDS = (0, 1, 2)


def validation_config():
    cfg = load_config()
    cfg["mppi"].update(num_samples=32, horizon=20)
    cfg["bara"].update(risk_budget_enabled=True, budget_strategy="threshold",
                       mc_checkpoints=[128, 384])
    return cfg


def run_episode(scene, seed, variant, cfg):
    adaptive, escape = VARIANTS[variant]
    options = dict(cfg["bara"], adaptive_exploration=adaptive, escape_enabled=escape)
    planner = build_planner("BARA", seed, {**cfg, "bara": options})
    sim = Simulator(scene, robot_params=planner.params, **cfg["simulation"])
    obs, done, info = sim.reset(seed)
    times, variances, scales = [], [], []
    first_escape = first_recovery = None
    guided_steps = evaluations = 0
    while not done:
        start = perf_counter()
        action, debug = planner.plan(obs)
        times.append(1000 * (perf_counter() - start))
        evaluations += debug.risk_evaluations
        scales.append(planner.last_variance_scale)
        variances.append(planner.sampling_variance)
        if planner.escape_target is not None:
            guided_steps += 1
            if first_escape is None:
                first_escape = len(times)
        if planner.recovery_count and first_recovery is None:
            first_recovery = len(times)
        obs, done, info = sim.step(action)

    frames = sim.trajectory
    path = np.array([(f.robot.x, f.robot.y) for f in frames])
    gap = min((hypot(f.robot.x - o.x, f.robot.y - o.y) - planner.params.radius - o.radius
               for f in frames for o in f.obstacles), default=np.inf)
    var_v, var_w = np.mean(variances, axis=0)
    row = {
        "scenario": scene, "seed": seed, "variant": variant,
        "risk_budget_enabled": int(planner.risk_budget_enabled),
        "budget_strategy": planner.budget_strategy,
        "adaptive_exploration": int(adaptive), "escape_enabled": int(escape),
        "num_candidates": planner.num_samples, "horizon": planner.horizon,
        "mc_checkpoints": "/".join(map(str, planner.risk_evaluator.checkpoints)),
        "outcome": next(k for k, v in info.items() if v),
        "reached": int(info["reached"]), "collision": int(info["collision"]),
        "timeout": int(info["timeout"]), "steps": len(times),
        "path_length_m": np.linalg.norm(np.diff(path, axis=0), axis=1).sum(),
        "min_clearance_m": gap, "final_goal_distance_m": np.linalg.norm(path[-1] - obs.goal),
        "escape_count": planner.escape_count, "recovery_count": planner.recovery_count,
        "abort_count": planner.abort_count, "guided_steps": guided_steps,
        "first_escape_step": first_escape, "first_recovery_step": first_recovery,
        "variance_scale_min": min(scales), "variance_scale_mean": np.mean(scales),
        "variance_scale_max": max(scales), "variance_v_mean": var_v, "variance_w_mean": var_w,
        "plan_time_mean_ms": np.mean(times), "plan_time_p95_ms": np.percentile(times, 95),
        "risk_evaluations_total": evaluations,
    }
    return row, frames


def check_pairing(scene, runs):
    """Require identical world prefixes and no effects from inactive modules."""
    longest = max((frames for _, frames in runs.values()), key=len)
    for row, frames in runs.values():
        if any(a.obstacles != b.obstacles for a, b in zip(longest, frames)):
            raise AssertionError("unpaired simulator worlds")
        if not row["adaptive_exploration"] and row["variance_scale_mean"] != 1:
            raise AssertionError("disabled exploration changed variance")
        if not row["escape_enabled"] and row["guided_steps"]:
            raise AssertionError("disabled escape changed guidance")
    if scene == "E":
        escape, guided = runs["escape"]
        before = (escape["first_escape_step"] or len(guided) + 1) - 1
        baseline = runs["budget"][1]
        if baseline[:before] != guided[:before]:
            raise AssertionError("escape changed the trajectory before activation")
    if scene == "D":
        # Moving traffic only, so the static blocker gate should never fire.
        full, frames = runs["full"]
        if full["escape_count"] or runs["explore"][1] != frames:
            raise AssertionError("dynamic-only scene changed with dormant escape")


def write_plot(rows, histories, output):
    """Draw the actual E paths, then summarize equally weighted B/D episodes."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK", "Noto Sans SC",
             "SimHei", "DejaVu Sans"]
    ink, muted = "#17344b", "#476377"
    colors = {"budget": "#b15229", "escape": "#08736d", "explore": "#1469ae", "full": "#7143ab"}
    names = {"budget": "仅风险预算", "escape": "预算＋脱困", "explore": "预算＋探索", "full": "三项全开"}
    styles = {"budget": "-", "escape": "-", "full": (0, (3, 2))}
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    with mpl.rc_context({"font.sans-serif": fonts, "axes.unicode_minus": False,
                         "text.color": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.edgecolor": "#ccdae2", "axes.titlecolor": ink}):
        fig = Figure(figsize=(15, 9), facecolor="#f5f8fb")
        fig.text(0.05, 0.932, "BARA-MPPI   /   局部脱困与自适应探索", size=21, weight="bold")
        fig.text(0.95, 0.935, f"每组 {len(seeds)} 个种子   ·   仅功能验证，不足以判优劣",
                 ha="right", color=muted, size=12)
        fig.text(0.05, 0.86, "E    局部极小值场景的实际轨迹（m）", size=14, weight="bold")
        handles = []
        for key in CASES["E"]:
            count = sum(r["reached"] for r in rows if r["scenario"] == "E" and r["variant"] == key)
            handles.append(Line2D([], [], color=colors[key], ls=styles[key], lw=2.6,
                                  label=f"{names[key]}   到达 {count}/{len(seeds)}"))
        fig.legend(handles=handles, ncol=3, frameon=False, loc="center right",
                   bbox_to_anchor=(0.96, 0.867), fontsize=11)
        for i, seed in enumerate(seeds):
            width = 0.93 / len(seeds)
            ax = fig.add_axes([0.05 + i * width, 0.52, width - 0.03, 0.28])
            initial = histories[seed, "budget"][0]
            for o in initial.obstacles:
                ax.add_patch(Circle((o.x, o.y), o.radius, fc="#cbd6de", ec="#879eae", lw=0.8))
            for key in ("escape", "full", "budget"):
                frames = histories[seed, key]
                xy = np.array([(f.robot.x, f.robot.y) for f in frames])
                ax.plot(*xy.T, color=colors[key], ls=styles[key], lw=2.1)
                ax.scatter(*xy[-1], s=32, color=colors[key], zorder=4)
            ax.scatter(initial.robot.x, initial.robot.y, marker="o", s=36, c=ink, zorder=5)
            ax.scatter(*initial.goal, marker="*", s=150, color=ink, zorder=5)
            ax.set(aspect="equal", xlim=(0, 12), ylim=(0, 8), xticks=range(0, 13, 2),
                   yticks=range(0, 9, 2))
            ax.text(0.035, 0.89, f"种子 {seed}", transform=ax.transAxes, weight="bold")
            ax.tick_params(length=0, labelsize=9)
        fig.text(0.05, 0.435, "B    密集障碍     /     D    不确定运动", size=14, weight="bold")
        fig.text(0.95, 0.436, "同一场景按种子配对，计时只包含单次规划", size=11, color=muted, ha="right")
        groups = [(scene, key) for scene in ("B", "D") for key in CASES[scene]]
        y = [5, 4, 2.6, 1.6, 0.6]
        metrics = [("reached", "到达次数"), ("variance_scale_mean", "采样方差倍率（均值）"),
                   ("plan_time_mean_ms", "每步规划耗时（ms，均值）")]
        for i, (metric, title) in enumerate(metrics):
            ax = fig.add_axes([0.17 + i * 0.27, 0.115, 0.235, 0.245])
            vals = []
            for scene, key in groups:
                group = [r[metric] for r in rows if r["scenario"] == scene and r["variant"] == key]
                vals.append(sum(group) if i == 0 else np.mean(group))
            limit = [len(seeds), 2, max(vals) or 1][i]
            ax.set(xlim=(0, 1.22 * limit), ylim=(0, 5.6), yticks=y)
            ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=12)
            ax.set_yticklabels([f"{s}    {names[k]}" for s, k in groups] if i == 0 else [])
            ax.tick_params(length=0, pad=8)
            ax.set_xticks([])
            ax.spines[:].set_visible(False)
            if i == 1:
                ax.axvline(1, color=ink, ls=":", lw=1, zorder=3)
            for height, (_, key), value in zip(y, groups, vals):
                ax.barh(height, limit, color="#edf2f6", height=0.46)
                ax.barh(height, value, color=colors[key], height=0.46)
                label = f"{value}/{len(seeds)}" if i == 0 else f"{value:.2f}"
                ax.text(value + 0.025 * limit, height, label, va="center", weight="bold")
        fig.text(0.05, 0.045, "圆点为轨迹端点，星号为目标。方差倍率基于限幅前的高斯控制扰动，虚线表示固定方差。"
                 "各回合等权，包含碰撞和超时。", size=10, color=muted)
        fig.savefig(output, dpi=160)


def validate(cfg, output: Path, seeds=SEEDS):
    output.mkdir(exist_ok=True, parents=True)
    rows, histories = [], {}
    for scene, variants in CASES.items():
        for seed in seeds:
            runs = {}
            for variant in variants:
                row, frames = run_episode(scene, seed, variant, cfg)
                runs[variant] = row, frames
                rows.append(row)
                if scene == "E":
                    histories[seed, variant] = frames
                print(scene, seed, variant, row["outcome"], row["steps"],
                      f"{row['plan_time_mean_ms']:.2f} ms", flush=True)
            check_pairing(scene, runs)
    with (output / "phase5_extension.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_plot(rows, histories, output / "phase5_extension.png")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if not 1 <= len(args.seeds) <= 3 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("choose one to three distinct nonnegative seeds for functional checks")
    validate(validation_config(), args.out, tuple(args.seeds))


if __name__ == "__main__":
    main()
