"""圆形障碍真值模型。规划器仅接收当前时刻的 ObstacleState。"""

from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin, sqrt, tau
from numbers import Integral, Real

import numpy as np


def _finite(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True, slots=True)
class Obstacle:
    """仿真器的初始条件与运动参数，长度用 m，时间用 s。"""

    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    motion: str = "static"
    period: float = 6.0
    turn_time: float = 3.0

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.radius, self.vx, self.vy, self.period, self.turn_time)
        if not all(_finite(v) for v in values):
            raise ValueError("obstacle parameters must be finite numbers")
        if self.radius <= 0 or self.period <= 0 or self.turn_time <= 0:
            raise ValueError("radius, period and turn_time must be positive")
        if self.motion not in ("static", "linear", "periodic", "random_turn",
                               "random_accel", "sudden_turn"):
            raise ValueError("unknown obstacle motion")
        if self.motion == "static" and (self.vx or self.vy):
            raise ValueError("static obstacle must have zero velocity")


@dataclass(frozen=True, slots=True)
class ObstacleState:
    """单帧可观测量，不引用运动参数、随机流或轨迹。"""

    x: float
    y: float
    radius: float
    vx: float
    vy: float


def generate_trajectory(
    obstacle: Obstacle, dt: float, steps: int, rng: np.random.Generator
) -> tuple[ObstacleState, ...]:
    """为仿真与离线评分生成 [0, steps] 真值，所有随机性均来自调用方的 rng。

    周期运动为逆时针圆周，突变在 turn_time 随机左转或右转 90°。
    随机转向和变速先按当帧速度平移，再按 sqrt(dt) 缩放的噪声更新航向或速率。
    """
    if not _finite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")

    x, y, r = obstacle.x, obstacle.y, obstacle.radius
    vx, vy, motion = obstacle.vx, obstacle.vy, obstacle.motion
    initial = ObstacleState(x, y, r, vx, vy)
    if motion == "static":
        return (initial,) * (steps + 1)

    states = [initial]
    if motion == "periodic":
        omega = tau / obstacle.period
        for i in range(1, steps + 1):
            angle = omega * i * dt
            c, s = cos(angle), sin(angle)
            ux, uy = c * vx - s * vy, s * vx + c * vy
            px = x + (uy - vy) / omega
            py = y + (vx - ux) / omega
            states.append(ObstacleState(px, py, r, ux, uy))
    elif motion in ("linear", "sudden_turn"):
        turn = obstacle.turn_time
        for i in range(1, steps + 1):
            t = i * dt
            if motion == "sudden_turn" and t >= turn:
                break
            states.append(ObstacleState(x + vx * t, y + vy * t, r, vx, vy))
        if motion == "sudden_turn" and len(states) <= steps:
            side = 1 if rng.random() < 0.5 else -1
            ux, uy = -side * vy, side * vx
            for i in range(len(states), steps + 1):
                px = x + vx * turn + ux * (i * dt - turn)
                py = y + vy * turn + uy * (i * dt - turn)
                states.append(ObstacleState(px, py, r, ux, uy))
    else:
        speed, heading = hypot(vx, vy), atan2(vy, vx)
        scale = 1.0
        for _ in range(steps):
            x, y = x + vx * dt, y + vy * dt
            noise = sqrt(dt) * rng.normal()
            if motion == "random_turn":
                heading += 0.55 * noise
                vx, vy = speed * cos(heading), speed * sin(heading)
            else:
                scale = min(1.75, max(0.25, scale + 0.4 * noise))
                vx, vy = scale * obstacle.vx, scale * obstacle.vy
            states.append(ObstacleState(x, y, r, vx, vy))
    return tuple(states)
