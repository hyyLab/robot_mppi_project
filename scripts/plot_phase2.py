"""Rebuild both phase-two figures from executed frames: python -m scripts.plot_phase2."""

from math import cos, hypot, pi, sin
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

from environment.obstacles import Obstacle
from environment.robot import RobotParams, RobotState
from environment.scenarios import Scenario
from environment.simulator import Simulator, check_collision


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
INK, MUTED, GRID = "#142e42", "#506978", "#dae4e9"
TEAL, ORANGE, RED, GOLD = "#00786c", "#ba530f", "#ba3032", "#efb137"
STATIC, MOVING = "#849aaa", "#ffe1c5"


def canvas(size, title, subtitle):
    fig = Figure(figsize=size, facecolor="#f7f9fa")
    fig.text(0.046, 0.92, title, size=21, weight="bold", color=INK)
    fig.text(0.047, 0.865, subtitle, size=11, color=MUTED)
    return fig


def grid(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=10)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def draw_robot(ax, state, radius):
    ax.add_patch(Circle((state.x, state.y), radius, fc=TEAL, ec="white", lw=0.8, zorder=4))
    dx, dy = radius * cos(state.theta), radius * sin(state.theta)
    arrow = [(state.x + a*dx - b*dy, state.y + a*dy + b*dx)
             for a, b in [(0.75, 0), (-0.4, 0.5), (-0.4, -0.5)]]
    ax.add_patch(Polygon(arrow, facecolor="white", zorder=5))


def draw_layout(ax, first):
    ax.set_aspect("equal")
    for obj in first.obstacles:
        moving = obj.vx or obj.vy
        ax.add_patch(Circle((obj.x, obj.y), obj.radius, fc=MOVING if moving else STATIC,
                            ec=ORANGE if moving else MUTED, lw=0.9))
    ax.plot(*first.goal, marker="*", ms=15, color=GOLD, mec="#87550a", mew=0.8, zorder=6)


def motion_figure(params):
    scene = Scenario(RobotState(), (8.7, 3.2), (
        Obstacle(2, 1.5, 0.48), Obstacle(4.65, 1.45, 0.73), Obstacle(6.8, 2.35, 0.45),
    ))
    # Segment end times (s) and requested velocities, before actuator limits.
    segments = [(3, (1.2, 0)), (4, (0, 0)), (5, (0, pi/2)), (6, (0, 0)),
                (8, (1, 0)), (11, (1, -pi/6)), (14, (1, 0)), (15, (0, 0))]
    sim = Simulator(scene, **params)
    first, done, info = sim.reset(SEED)
    commands = []
    for end, u in segments:
        while not done and len(commands) < round(end / sim.dt):
            _, done, info = sim.step(u)
            commands.append(u)
    if not info["reached"]:
        raise RuntimeError(f"Motion example did not reach the goal: {info}")

    frames = sim.trajectory
    states = [f.robot for f in frames]
    t = np.arange(len(frames)) * sim.dt
    radius = sim.robot_params.radius
    clearance = min(hypot(s.x - o.x, s.y - o.y) - radius - o.radius
                    for s in states for o in first.obstacles)
    fig = canvas((14, 7), "差速机器人的运动与速度限幅",
                 f"固定控制序列     /     步长 {sim.dt:g} s     /     "
                 f"到达用时 {t[-1]:.2f} s     /     最小边界间距 {clearance:.3f} m")
    path = fig.add_axes([0.062, 0.213, 0.49, 0.565])
    grid(path, "机器人中心轨迹")
    path.set(xlim=(-0.7, 9.4), ylim=(-0.85, 4.8), xticks=range(10), yticks=range(5),
             xlabel="x  (m)", ylabel="y  (m)")
    draw_layout(path, first)
    path.plot([s.x for s in states], [s.y for s in states], color=TEAL, lw=2.2)
    for sec in (0, 2, 6, 8, 10, 12):
        state = states[round(sec / sim.dt)]
        draw_robot(path, state, radius)
        label = "4–6 s" if sec == 6 else f"{sec} s"
        path.text(state.x, state.y + (0.55 if sec >= 10 else -0.55), label,
                  ha="center", va="center", color=INK, size=10)
    draw_robot(path, states[-1], radius)
    path.text(states[-1].x, states[-1].y + 0.55, f"{t[-1]:.2f} s",
              ha="center", va="center", color=TEAL, weight="bold")

    for i, (field, title, bottom, limits) in enumerate([
        ("v", "线速度  (m/s)", 0.575, (-0.12, 1.34)),
        ("w", "角速度  (rad/s)", 0.213, (-0.8, 1.82)),
    ]):
        ax = fig.add_axes([0.62, bottom, 0.34, 0.203])
        grid(ax, title)
        ax.set(xlim=(0, 15), ylim=limits, xticks=range(0, 16, 3))
        ax.stairs(np.asarray(commands)[:, i], t, baseline=None, color=ORANGE,
                  lw=1.9, ls="--", label="指令")
        ax.plot(t, [getattr(s, field) for s in states], color=TEAL, lw=2, label="实际")
        if i == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.015),
                      ncol=2, frameon=False, fontsize=10)
        else:
            ax.set_xlabel("时间  (s)")
    fig.text(0.047, 0.054, "绿色圆盘按车体半径绘制，白色箭头表示朝向。"
             "机器人在 4–6 s 原地转向，随后前进并向右转弯，进入星标目标的容差范围后结束。", color=MUTED)
    print(f"Motion: {len(commands)} steps, t={t[-1]:.2f} s, clearance={clearance:.6f} m, {info}")
    return fig


def scenarios_figure(params):
    fig = canvas((15, 9.5), "六类导航场景与障碍物轨迹",
                 f"种子 {SEED}     /     坐标单位为米     /     机器人保持静止，记录前 8 s 的运动，发生碰撞时提前结束")
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.052, right=0.967, top=0.797, bottom=0.112, hspace=0.31, wspace=0.13)
    names = ("空旷环境", "密集通道", "动态环境", "不确定运动", "U 型陷阱", "混合环境")
    for ax, code, title in zip(axes.flat, "ABCDEF", names):
        sim = Simulator(code, **params)
        first, done, info = sim.reset(SEED)
        for _ in range(round(8 / sim.dt)):
            if done:
                break
            _, done, info = sim.step((0, 0))
        frames = sim.trajectory
        duration = (len(frames) - 1) * sim.dt
        grid(ax, f"{code}    {title}")
        ax.set(xlim=(0, 12), ylim=(0, 8), xticks=range(0, 13, 3), yticks=range(0, 9, 2))
        draw_layout(ax, first)
        draw_robot(ax, first.robot, sim.robot_params.radius)
        for track in zip(*(f.obstacles for f in frames)):
            if not (track[0].vx or track[0].vy):
                continue
            ax.plot([o.x for o in track], [o.y for o in track], color=ORANGE, lw=1.6)
            last = track[-1]
            ax.plot(last.x, last.y, "o", color=ORANGE, ms=4)
            if check_collision(frames[-1].robot, (last,), sim.robot_params.radius):
                ax.add_patch(Circle((last.x, last.y), last.radius, fc="none", ec=RED, lw=1.8, zorder=7))
        if info["collision"]:
            ax.text(1, 1.05, f"{duration:.2f} s  碰撞", ha="right", va="bottom",
                    transform=ax.transAxes, color=RED, weight="bold")
        print(f"{code}: {len(first.obstacles)} obstacles, t={duration:.2f} s, {info}")

    markers = [("o", TEAL, TEAL, "机器人"), ("*", GOLD, "#87550a", "目标"),
               ("o", STATIC, MUTED, "静态障碍"), ("o", MOVING, ORANGE, "动态障碍初始位置"),
               ("o", "none", RED, "碰撞时的障碍轮廓")]
    handles = [Line2D([], [], marker=m, ls="none", mfc=fc, mec=ec, ms=13 if m == "*" else 10,
                      label=label) for m, fc, ec, label in markers]
    handles.insert(4, Line2D([], [], color=ORANGE, marker="o", ms=4, label="中心轨迹与末帧"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               frameon=False, ncol=len(handles), fontsize=10.5)
    return fig


def main():
    config = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
    params = dict(config["simulation"], robot_params=RobotParams(**config["robot"]))
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                            "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.labelcolor": MUTED, "text.color": INK}):
        motion_figure(params).savefig(output / "phase2_robot_motion.png", dpi=165)
        scenarios_figure(params).savefig(output / "phase2_scenarios.png", dpi=165)


if __name__ == "__main__":
    main()
