"""Illustrate two F near approaches from stored traces. Never rerun a planner."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.phase9_formal import OUT


def _trace(folder, seed):
    fields = ["algorithm", "mode", "seed", "step", "source", "continuous_gap_m"]
    data = pd.read_csv(folder / "actions_F.csv.gz", usecols=fields, float_precision="round_trip")
    episode = data[data.algorithm.eq("Lite-Guide") & data.seed.eq(seed)]
    return tuple(episode.loc[episode["mode"] == m].reset_index(drop=True)
                 for m in ("native", "deadline"))


def draw(out):
    native, limited = _trace(out / "first", 17)
    a, b = _trace(out / "second", 1028)
    np.testing.assert_array_equal(a.continuous_gap_m, b.continuous_gap_m)
    if not b.source.eq("plan").all():
        raise ValueError("expected unbraked comparison")
    ink, blue, green, orange = "#173148", "#3259AD", "#00816C", "#BB4816"
    with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "text.color": ink, "axes.labelcolor": ink,
                         "ytick.color": ink, "xtick.color": ink, "axes.unicode_minus": False}):
        fig = Figure(figsize=(13.6, 4.9), facecolor="white")
        left = fig.add_axes([.058, .165, .526, .58])
        right = fig.add_axes([.666, .165, .305, .58])
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.7, color="#DAE3EB")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.axhline(0, color="#94A9BA", lw=1)
            ax.set_xlabel("仿真时间（秒）", labelpad=7)
        fig.text(.058, .89, "F / 17    五次制动后的净距变化", fontsize=16, weight="bold")
        fig.text(.666, .89, "F / 1028    无制动时的近接", fontsize=16, weight="bold")
        fig.text(.666, .805, "局部放大，原生与截止曲线重合", fontsize=11)
        handles = []
        for data, name, color in ((native, "原生", blue), (limited, "8 ms", green)):
            gap = data.continuous_gap_m * 100
            line, = left.plot(data.step*.05, gap, color=color, lw=1.8,
                              label=f"{name} 最小 {gap.min():.2f} cm")
            i = gap.idxmin()
            left.scatter(data.step[i]*.05, gap[i], s=52, color=color, edgecolor="white", zorder=4)
            handles.append(line)
        late = limited[limited.source == "brake"]
        left.scatter(late.step*.05, 100*late.continuous_gap_m, marker="v", color=orange,
                     s=46, edgecolor="white", linewidth=.6, zorder=5)
        handles.append(Line2D([], [], ls="none", marker="v", color=orange, label="制动"))
        left.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
                    frameon=False, ncol=3, fontsize=10, columnspacing=1.25)
        left.set(xlim=(0, 25), ylim=(-2, 140), ylabel="区间最小净距（厘米）")
        close = a[a.step.between(237, 247)]
        x, y = close.step*.05, close.continuous_gap_m*1000
        right.plot(x, y, color=green, marker="o", ms=5, lw=1.8)
        right.set(xlim=(11.835, 12.365), ylim=(-1, 56), ylabel="区间最小净距（毫米）",
                  xticks=[11.9, 12, 12.1, 12.2, 12.3])
        right.annotate(f"{y.min():.2f} mm", (x[y.idxmin()], y.min()), (12.1, 23),
                       arrowprops=dict(arrowstyle="-", color=ink), fontsize=13,
                       ha="center", weight="bold")
        fig.savefig(out / "clearance_F.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    draw(parser.parse_args().out)
