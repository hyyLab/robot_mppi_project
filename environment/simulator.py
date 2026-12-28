"""Discrete navigation episodes. Only the current observation goes to the planner."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral, Real
from typing import TypedDict

import numpy as np

from .obstacles import ObstacleState, generate_trajectory
from .robot import RobotParams, RobotState, step_robot
from .scenarios import Scenario, make_scenario


@dataclass(frozen=True, slots=True)
class Observation:
    """One synchronized frame, with no obstacle motion models or future states."""

    robot: RobotState
    obstacles: tuple[ObstacleState, ...]
    goal: tuple[float, float]


class Info(TypedDict):
    collision: bool
    reached: bool
    timeout: bool


def check_collision(
    robot: RobotState, obstacles: Sequence[ObstacleState], robot_radius: float
) -> bool:
    """Exact tangency is allowed. Check both bodies at the same sample time."""
    return any(
        hypot(robot.x - obs.x, robot.y - obs.y) < robot_radius + obs.radius
        for obs in obstacles
    )


def _finite(value: Real) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


class Simulator:
    """Run a seeded benchmark family or a fixed custom layout with seeded motion."""

    def __init__(
        self,
        scenario: str | Scenario = "A",
        *,
        dt: float = 0.05,
        max_steps: int = 600,
        goal_tolerance: float = 0.25,
        robot_params: RobotParams = RobotParams(),
    ) -> None:
        if not isinstance(scenario, (str, Scenario)):
            raise ValueError("scenario must be a family name or a Scenario")
        if not _finite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not _finite(goal_tolerance) or goal_tolerance < 0:
            raise ValueError("goal_tolerance must be nonnegative and finite")
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_tolerance = float(goal_tolerance)
        self.robot_params = robot_params
        self._scenario = scenario
        self._tracks: tuple[tuple[ObstacleState, ...], ...] = ()
        self._trajectory: list[Observation] = []
        self._done = False

    @property
    def trajectory(self) -> tuple[Observation, ...]:
        """Read-only snapshot of executed truth, from reset through the latest frame."""
        return tuple(self._trajectory)

    def reset(self, seed: int = 0) -> tuple[Observation, bool, Info]:
        """Start at frame zero and check for an initial collision or arrival."""
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        scene = self._scenario
        if isinstance(scene, str):
            scene = make_scenario(scene, seed, robot_radius=self.robot_params.radius)
        scene.start.validate_limits(self.robot_params)
        if len(scene.goal) != 2 or not all(_finite(v) for v in scene.goal):
            raise ValueError("goal must contain two finite coordinates")
        goal = (float(scene.goal[0]), float(scene.goal[1]))

        # A child stream per obstacle keeps all prefixes stable if the run length
        # changes. Neither the controller nor layout generation consumes these draws.
        streams = np.random.SeedSequence(seed).spawn(len(scene.obstacles))
        self._tracks = tuple(
            generate_trajectory(obs, self.dt, self.max_steps, np.random.default_rng(stream))
            for obs, stream in zip(scene.obstacles, streams)
        )
        self._trajectory = []
        return self._record(scene.start, goal)

    def step(self, u: Sequence[float] | np.ndarray) -> tuple[Observation, bool, Info]:
        """Execute one command, applying the shared speed and acceleration limits."""
        if not self._trajectory or self._done:
            raise RuntimeError("call reset() before stepping a new episode")
        prev = self._trajectory[-1]
        robot = step_robot(prev.robot, u, self.dt, self.robot_params)
        return self._record(robot, prev.goal)

    def _record(
        self, robot: RobotState, goal: tuple[float, float]
    ) -> tuple[Observation, bool, Info]:
        index = len(self._trajectory)
        obstacles = tuple(track[index] for track in self._tracks)
        obs = Observation(robot, obstacles, goal)
        self._trajectory.append(obs)

        # Assign exactly one outcome, even at the last allowed step.
        collision = check_collision(robot, obstacles, self.robot_params.radius)
        reached = not collision and hypot(robot.x - goal[0], robot.y - goal[1]) <= self.goal_tolerance
        timeout = not collision and not reached and index >= self.max_steps
        self._done = collision or reached or timeout
        return obs, self._done, Info(collision=collision, reached=reached, timeout=timeout)
