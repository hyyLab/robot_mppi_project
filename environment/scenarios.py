"""Seeded 12 m × 8 m layouts. The drawing window does not act as a wall."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .obstacles import Obstacle
from .robot import RobotState


@dataclass(frozen=True, slots=True)
class Scenario:
    """Simulator input, including the private initial motion specifications."""

    start: RobotState
    goal: tuple[float, float]
    obstacles: tuple[Obstacle, ...]


_FAMILIES = {
    "A": "open", "B": "dense", "C": "dynamic",
    "D": "uncertain", "E": "local_minima", "F": "mixed",
}


def _dense(rng, robot_radius):
    # Alternate the openings above and below the start-goal line. The inner
    # pair of discs leaves 0.17 m on each side of a centered robot.
    radius = 0.46
    for x, gap_y in ((3.4, 3), (6, 5), (8.6, 3)):
        x += rng.uniform(-0.35, 0.35)
        gap_y += rng.uniform(-0.5, 0.5)
        for sign in (-1, 1):
            y = gap_y + sign * (radius + robot_radius + 0.17)
            while radius <= y <= 8 - radius:
                yield Obstacle(x, y, radius)
                y += sign * 0.84


def _local_minima(rng):
    # A closed back and two arms facing the approaching robot.
    back, center = rng.uniform(7, 8), rng.uniform(3.65, 4.35)
    for j in range(-2, 3):
        yield Obstacle(back, center + j * 0.8, 0.43)
    for j in (-2, 2):
        for i in range(1, 6):
            yield Obstacle(back - i * 0.8, center + j * 0.8, 0.43)


def _moving(rng, family):
    motions = {
        "dynamic": ["linear", "linear", "periodic"],
        "uncertain": ["random_turn", "random_accel", "sudden_turn"],
        "mixed": ["linear", "periodic", "random_turn", "linear", "random_accel", "sudden_turn"],
    }[family]
    rng.shuffle(motions)
    direction = rng.choice([-1, 1])
    for i in range(6):
        x = 2.65 + 1.34 * i + rng.uniform(-0.14, 0.14)
        motion = motions[i % len(motions)]
        # Stagger crossings from both sides along the start-goal line.
        if motion == "periodic":
            vy = direction * rng.uniform(0.42, 0.58)
            y = 4 - direction * rng.uniform(0.3, 1.1)
        else:
            vy = direction * rng.uniform(0.14, 0.2)
            y = 4 - vy * (x - 1) / rng.uniform(0.6, 0.95)
        yield Obstacle(
            x, y, rng.uniform(0.23, 0.38), vy=vy, motion=motion,
            period=rng.uniform(8, 11), turn_time=rng.uniform(2, 6),
        )
        if family == "mixed":
            yield Obstacle(
                x + rng.uniform(-0.13, 0.13), 4 + direction * rng.uniform(1.2, 3),
                rng.uniform(0.32, 0.52),
            )
        direction *= -1


def make_scenario(name: str, seed: int, robot_radius: float = 0.25) -> Scenario:
    """Build A–F by letter or English name, using only a local random stream."""
    if not isinstance(name, str):
        raise ValueError("Expected a scenario letter or name")
    family = _FAMILIES.get(name.upper(), name.lower())
    if family not in _FAMILIES.values():
        raise ValueError(f"Unknown scenario: {name}")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Expected a non-negative integer seed")
    if isinstance(robot_radius, bool) or not isinstance(robot_radius, Real):
        raise ValueError("Expected a numeric radius")
    if not 0 < robot_radius <= 1:
        raise ValueError("Robot must fit inside the drawing window at both endpoints")

    rng = np.random.default_rng(seed)
    start, goal = RobotState(1.0, 4.0), (11.0, 4.0)
    if family == "open":
        obstacles = (
            Obstacle(x + rng.uniform(-0.35, 0.35), rng.uniform(1, 7), rng.uniform(0.3, 0.6))
            for x in (3, 6, 9)
        )
    elif family == "dense":
        obstacles = _dense(rng, robot_radius)
    elif family == "local_minima":
        obstacles = _local_minima(rng)
    else:
        obstacles = _moving(rng, family)

    return Scenario(start, goal, tuple(obstacles))
