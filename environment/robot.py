"""Shared discrete differential-drive dynamics, in metres, radians and seconds."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np


def _finite(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


@dataclass(frozen=True, slots=True)
class RobotParams:
    """Symmetric speed and acceleration bounds and circular footprint."""

    max_v: float = 1.0
    max_w: float = 1.5
    max_acc_v: float = 1.0
    max_acc_w: float = 2.0
    radius: float = 0.25

    def __post_init__(self):
        for field in fields(self):
            value = _finite(getattr(self, field.name), field.name)
            if value <= 0:
                raise ValueError(f"{field.name} must be positive")
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True, slots=True)
class RobotState:
    """Pose and applied velocities. Heading is continuous across +/- pi."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    v: float = 0.0
    w: float = 0.0

    def __post_init__(self):
        for field in fields(self):
            value = _finite(getattr(self, field.name), field.name)
            object.__setattr__(self, field.name, value)

    def validate_limits(self, params: RobotParams) -> None:
        if abs(self.v) > params.max_v or abs(self.w) > params.max_w:
            raise ValueError("initial velocity exceeds robot speed limits")


def _limit(target: float, current: float, maximum: float, delta: float) -> float:
    """Project onto the intersection of the speed and acceleration intervals."""
    lower = max(-maximum, current - delta)
    upper = min(maximum, current + delta)
    return min(upper, max(lower, target))


def step_robot(
    state: RobotState,
    u: Sequence[float] | np.ndarray,
    dt: float,
    params: RobotParams = RobotParams(),
) -> RobotState:
    """Apply a requested (v, w) for one Euler step using the old heading."""
    state.validate_limits(params)
    dt = _finite(dt, "dt")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if isinstance(u, np.ndarray):
        if u.shape != (2,):
            raise ValueError("control must have shape (2,)")
    elif not isinstance(u, Sequence) or len(u) != 2:
        raise ValueError("control must contain exactly two velocities")

    v = _limit(_finite(u[0], "v"), state.v, params.max_v, params.max_acc_v * dt)
    w = _limit(_finite(u[1], "w"), state.w, params.max_w, params.max_acc_w * dt)
    return RobotState(
        x=state.x + v * math.cos(state.theta) * dt,
        y=state.y + v * math.sin(state.theta) * dt,
        theta=state.theta + w * dt,
        v=v,
        w=w,
    )
