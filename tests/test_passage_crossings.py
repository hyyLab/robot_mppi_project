"""Offline classification uses executed motion, independent of planner targets."""

from dataclasses import replace
from math import cos, sin

import pytest

from environment.obstacles import ObstacleState
from environment.robot import RobotState
from environment.simulator import Observation, Simulator
from evaluation.passage_crossings import crossings


def _frames(path, angle=0.0):
    def transform(x, y):
        return (x * cos(angle) - y * sin(angle) - 5,
                x * sin(angle) + y * cos(angle) + 7)

    # Reverse wall order and scramble the discs. Each inflated opening is 0.5 m.
    obstacles = tuple(ObstacleState(*transform(x, y), 0.25, 0, 0)
                      for x in (3, 1) for y in (0.75, -1.5, 1.5, -0.75))
    return [Observation(RobotState(*transform(*p)), obstacles, transform(5, 0))
            for p in path]


@pytest.mark.parametrize("angle", [0.0, 2.17])
def test_interpolate_forward_crossings_in_wall_order(angle):
    frames = _frames([(0, 0), (2, 0.4), (4, 5)], angle)
    events = crossings(frames, 0.25)
    assert [(e.step, e.gate, e.kind) for e in events] == [
        (1, 1, "through"), (2, 2, "outside"),
    ]
    assert [e.offset for e in events] == pytest.approx([0.2, 2.7])


def test_tangency_and_repeated_forward_crossing_with_blocked_second_pass():
    frames = _frames([(0, 0), (1, -0.25), (2, 0), (0, 0), (2, -1)])
    events = crossings(frames, 0.25)
    assert [(e.step, e.gate, e.kind) for e in events] == [
        (1, 1, "through"), (4, 1, "blocked"),
    ]
    assert [e.offset for e in events] == pytest.approx([-0.25, -0.5])


def test_inflation_closes_gap():
    assert crossings(_frames([(0, 0), (4, 0)]), 0.55) == []


def test_concave_detour_is_not_a_sequence_of_gates():
    initial = Simulator("E").reset(0)[0]
    end = replace(initial, robot=RobotState(*initial.goal))
    assert crossings([initial, end], 0.25) == []
