"""Common planner boundary and batched equivalent of environment.robot.step_robot."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np

from environment.obstacles import ObstacleState
from environment.robot import RobotParams, RobotState
from environment.simulator import Observation


@dataclass(frozen=True, slots=True)
class PlanDebug:
    """Forecasts for the returned plan. Only the simulator can report a real collision."""

    num_samples: int
    predicted_min_clearance: float
    predicted_collision_probability: float | None = None
    risk_evaluations: int = 0


def check_count(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class Planner(ABC):
    """Construct once per episode, with a generator independent of the simulator."""

    def __init__(self, robot_params: RobotParams, dt: float, rng: np.random.Generator):
        if isinstance(dt, bool) or not isinstance(dt, Real) or not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.params = robot_params
        self.dt = float(dt)
        self.rng = rng

    @abstractmethod
    def plan(self, obs: Observation) -> tuple[tuple[float, float], PlanDebug]:
        """Use only the current frame. Return one feasible command and diagnostics."""


@dataclass(frozen=True, slots=True)
class Rollout:
    """Applied controls and resulting states for N candidates at steps 1..H."""

    xy: np.ndarray        # (N, H, 2)
    heading: np.ndarray   # (N, H)
    controls: np.ndarray  # (N, H, 2)


def rollout(state: RobotState, requests: np.ndarray, dt: float, params: RobotParams) -> Rollout:
    """Project requested velocities, then integrate with the previous heading."""
    state.validate_limits(params)
    vmax = np.array([params.max_v, params.max_w])
    delta = dt * np.array([params.max_acc_v, params.max_acc_w])
    # Clipping speed first is equivalent to intersecting both bounds because
    # the previous velocities are feasible. Only the time axis is sequential.
    commands = np.clip(requests, -vmax, vmax)
    prev = np.array([state.v, state.w])
    for command in commands.swapaxes(0, 1):
        np.maximum(command, prev - delta, out=command)
        np.minimum(command, prev + delta, out=command)
        prev = command

    heading = state.theta + np.cumsum(commands[:, :, 1] * dt, axis=1)
    old = np.empty_like(heading)
    old[:, 0], old[:, 1:] = state.theta, heading[:, :-1]
    direction = np.stack((np.cos(old), np.sin(old)), axis=-1)
    xy = np.cumsum(direction * (dt * commands[:, :, :1]), axis=1)
    xy += (state.x, state.y)
    return Rollout(xy, heading, commands)


def clearance(
    xy: np.ndarray, obstacles: tuple[ObstacleState, ...], dt: float, radius: float
) -> np.ndarray:
    """Signed nearest gap at each step under a constant-velocity forecast."""
    times = dt * np.arange(1, xy.shape[1] + 1)
    gaps = np.full(xy.shape[:2], np.inf)
    for obj in obstacles:
        dx = xy[:, :, 0] - (obj.x + obj.vx * times)
        dy = xy[:, :, 1] - (obj.y + obj.vy * times)
        gap = np.sqrt(dx * dx + dy * dy) - (radius + obj.radius)
        np.minimum(gaps, gap, out=gaps)
    return gaps
