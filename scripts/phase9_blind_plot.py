"""Plot the registered paired rate differences from the archived phase 9.6 table."""

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from evaluation.phase9_formal import BASELINES
from scripts.phase9_blind import OUT


def draw(folder):
    table = pd.read_csv(folder / "comparisons.csv", float_precision="round_trip")
    tests = table[["mcnemar_holm_p", "seed_swap_holm_p"]].le(.05)
    if (len(table) != 24 or not table.batch.eq("blind").all()
            or not table.scenario.eq("all").all() or not table.n.eq(180).all()
            or not table.algorithm.eq("Lite-Guide").all()
            or not tests.iloc[:, 0].equals(tests.iloc[:, 1])):
        raise ValueError("expected the complete blind table with concordant Holm decisions")
    table = table.assign(passed=tests.all(axis=1)).set_index(
        ["metric", "mode", "baseline"], verify_integrity=True)
    ink, muted = "#183247", "#495F72"
    styles = [("native", "原生", "#12658A", "o", .16),
              ("deadline", "8 ms", "#B84B19", "s", -.16)]
    with mpl.rc_context({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "text.color": ink, "axes.labelcolor": ink,
                         "ytick.color": ink, "xtick.color": muted, "axes.unicode_minus": False}):
        fig = Figure(figsize=(13.2, 6.2), facecolor="white")
        fig.text(.136, .91, "Lite-Guide 相对六组对照的配对差", fontsize=18, weight="bold")
        handles = [Line2D([], [], color=color, marker=marker, lw=2, label=label)
                   for _, label, color, marker, _ in styles]
        fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.97, .925),
                   ncol=2, frameon=False, fontsize=11)
        levels = np.arange(len(BASELINES))[::-1]
        for column, (metric, title, ticks, limits) in enumerate([
                ("reached", "到达率差（百分点）    正值有利", range(0, 41, 10), (-2, 44)),
                ("collision", "离散碰撞率差（百分点）    负值有利", range(-16, 1, 4), (-17.2, 1))]):
            ax = fig.add_axes([.136 + column * .439, .195, .39, .59])
            ax.set_title(title, loc="left", pad=11, fontsize=12, weight="bold")
            ax.set(xticks=list(ticks), xlim=limits, ylim=(-.5, len(levels) - .5))
            ax.set_yticks(levels, BASELINES if not column else [""] * len(levels))
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=8, labelsize=11)
            for level in levels[::2]:
                ax.axhspan(level - .5, level + .5, color="#F2F6F8", lw=0)
            ax.grid(axis="x", color="#D9E2E9", lw=.7)
            ax.axvline(0, color="#7791A6", lw=1.2)
            for mode, _, color, marker, offset in styles:
                for y, baseline in zip(levels, BASELINES):
                    row = table.loc[metric, mode, baseline]
                    ax.hlines(y + offset, 100 * row.ci_low, 100 * row.ci_high,
                              color=color, lw=2.3, zorder=3)
                    ax.plot(100 * row.difference, y + offset, marker=marker, ms=7.2,
                            mec=color, mew=1.6, mfc=color if row.passed else "white", zorder=4)
        fig.text(.136, .06, "横线为种子簇 95% 区间，未做多重校正。实心表示两种检验均通过 Holm 校正，"
                 "空心表示均未通过。每项 180 对。", fontsize=10.5, color=muted)
        fig.savefig(folder / "paired_effects.png", dpi=160)
    return fig


if __name__ == "__main__":
    draw(OUT)
