"""Draw the executed native paths from the 9.3 logs, without replanning."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from environment.robot import RobotParams
from environment.simulator import Simulator
from scripts.phase9_narrow import ROOT, SCENES, SEEDS


def draw(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))["config"]
    episodes = pd.read_csv(out / "episodes.csv")
    outcomes = episodes[episodes["mode"] == "native"].set_index(["scenario", "seed", "algorithm"])
    actions = pd.read_csv(out / "actions.csv.gz")
    groups = actions[actions["mode"] == "native"].groupby(["scenario", "seed", "algorithm"])
    fig = Figure(figsize=(14, 7.8), facecolor="white")
    panels = fig.subplots(2, 3)
    ink, lite, narrow = "#20354a", "#af5018", "#007875"
    fig.subplots_adjust(left=.04, right=.985, top=.83, bottom=.055, wspace=.115, hspace=.26)
    fig.text(.04, .94, "Native paths through narrow gates and around a recess",
             size=19, weight="bold", color=ink)
    legend = [Line2D([], [], color=lite, lw=2, ls="--", label="BARA-Lite"),
              Line2D([], [], color=narrow, lw=3, label="BARA-Narrow"),
              Line2D([], [], marker="o", color=narrow, ls="", label="Narrow crossing frame"),
              Line2D([], [], marker="X", color=lite, ls="", label="Lite timeout"),
              Line2D([], [], marker="*", ms=12, color=ink, ls="", label="Goal"),
              Line2D([], [], marker="o", ms=10, color="#dfe7ee", ls="", label="Inflated obstacle")]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.033, .894),
               ncol=6, frameon=False, labelcolor=ink)
    for axes, scene in zip(panels, SCENES):
        for ax, seed in zip(axes, SEEDS):
            sim = Simulator(scene, robot_params=RobotParams(**cfg["robot"]), **cfg["simulation"])
            obs = sim.reset(seed)[0]
            for extra, color in [(sim.robot_params.radius, "#dfe7ee"), (0., "#aebfce")]:
                for o in obs.obstacles:
                    ax.add_patch(Circle((o.x, o.y), o.radius + extra, color=color, linewidth=0))
            for name, color, style, width in [("BARA-Narrow", narrow, "-", 3),
                                               ("BARA-Lite", lite, "--", 1.6)]:
                tr = groups.get_group((scene, seed, name))
                ax.plot([obs.robot.x, *tr.x], [obs.robot.y, *tr.y], style, color=color, lw=width)
                last = tr.iloc[-1]
                if name == "BARA-Narrow":
                    hits = tr[tr.crossing == "through"]
                    ax.scatter(hits.x, hits.y, s=52, color=narrow, edgecolor="white", zorder=5)
                elif outcomes.loc[(scene, seed, name), "timeout"]:
                    ax.scatter(last.x, last.y, marker="X", s=84, color=lite, edgecolor="white", zorder=5)
            ax.scatter(obs.robot.x, obs.robot.y, marker="o", color=ink, s=30, zorder=6)
            ax.scatter(*obs.goal, marker="*", s=160, color=ink, edgecolor="white", zorder=6)
            ax.set(title=f"{scene}   /   seed {seed}", aspect="equal", xlim=(0, 12), ylim=(0, 8))
            ax.set_xticks(range(0, 13, 2))
            ax.set_yticks(range(0, 9, 2))
            ax.tick_params(length=0, labelsize=8, pad=4, colors="#576f82")
            ax.title.set_color(ink)
            for edge in ax.spines.values():
                edge.set_color("#dfe7ee")
    with (out / "paths.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase9_narrow")
    draw(parser.parse_args().out)
