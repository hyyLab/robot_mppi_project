"""Geometric edge cases and offline integration with the benchmark."""

from math import hypot, inf, pi

import pytest

from environment.obstacles import Obstacle, ObstacleState
from environment.robot import RobotState
from environment.simulator import Observation
from evaluation.continuous_collision import continuous_collision_metrics as audit
from evaluation.continuous_collision import interpolation_bound, refined_clearance
from evaluation.continuous_collision import interpolation_bound, refined_clearance
from experiments import benchmark


def frame(x, *circles):
    obstacles = tuple(ObstacleState(cx, cy, r, 0, 0) for cx, cy, r in circles)
    return Observation(RobotState(x), obstacles, (10, 0))


def test_moving_bodies_cross_between_clear_frames_at_non_midpoint():
    frames = [frame(-1, (1, 0.1, 0.25)), frame(0, (-1, 0.1, 0.25))]
    row = audit(iter(frames), dt=0.3)
    assert row["discrete_collision"] == 0
    assert row["continuous_collision"] == row["interframe_crossing"] == row["continuous_only"] == 1
    assert row["continuous_min_time_s"] == row["crossing_time_s"] == pytest.approx(0.2)
    assert row["continuous_distance_at_min_m"] == pytest.approx(0.1)
    assert row["continuous_min_clearance_m"] == row["crossing_min_clearance_m"] == pytest.approx(-0.4)
    assert row["crossing_obstacle_index"] == 0


@pytest.mark.parametrize("offset, hit", [(0.5, 0), (0.5 - 1e-12, 1), (0.5 + 1e-12, 0)])
def test_strict_tangency(offset, hit):
    obstacle = (0, offset, 0.25)
    row = audit([frame(-1, obstacle), frame(1, obstacle)])
    assert row["continuous_collision"] == row["interframe_crossing"] == hit
    assert row["continuous_min_clearance_m"] == pytest.approx(offset - 0.5)


def test_parallel_motion_and_outside_segment_minimum():
    row = audit([frame(0, (1, 0, 0.25)), frame(1, (2, 0, 0.25)), frame(1, (3, 0, 0.25))])
    assert row["continuous_min_clearance_m"] == 0.5
    assert row["continuous_min_time_s"] == 0
    assert row["continuous_collision"] == row["discrete_collision"] == 0
    assert row["crossing_time_s"] is row["crossing_min_clearance_m"] is None


def test_terminal_overlap_is_not_a_crossing():
    obstacle = (0, 0, 0.25)
    row = audit([frame(-2, obstacle), frame(-0.25, obstacle)], dt=0.1)
    assert row["continuous_collision"] == row["discrete_collision"] == 1
    assert row["interframe_crossing"] == row["continuous_only"] == 0
    assert row["continuous_min_clearance_m"] == -0.25
    assert row["continuous_min_time_s"] == 0.1


def test_crossing_before_later_discrete_collision_keeps_both_records():
    obstacles = ((3, 0, 0.5), (0, 0.25, 0.25))
    row = audit([frame(x, *obstacles) for x in (-2, -1, 1, 3)], dt=0.2)
    assert row["interframe_crossing"] == row["discrete_collision"] == 1
    assert row["continuous_only"] == 0
    assert row["crossing_time_s"] == pytest.approx(0.3)
    assert row["crossing_obstacle_index"] == 1
    assert row["crossing_min_clearance_m"] == -0.25
    assert row["continuous_min_clearance_m"] == -0.75
    assert row["continuous_min_time_s"] == pytest.approx(0.6)


def test_reset_only_and_no_obstacles():
    row = audit([frame(0, (0.55, 0, 0.1))], robot_radius=0.5)
    assert row["discrete_collision"] == row["continuous_collision"] == 1
    assert row["continuous_min_time_s"] == 0 and row["interframe_crossing"] == 0
    empty = audit([frame(0), frame(1)])
    assert empty["continuous_min_clearance_m"] == inf
    assert empty["continuous_min_time_s"] is None and empty["continuous_collision"] == 0


@pytest.mark.parametrize("frames, kwargs", [
    ([], {}), ([frame(0)], {"dt": 0}), ([frame(0)], {"robot_radius": -1}),
    ([frame(0), frame(1, (0, 0, 1))], {}),
    ([frame(0, (0, 0, 1)), frame(1, (0, 0, 2))], {}),
])
def test_invalid_input_rejected(frames, kwargs):
    with pytest.raises(ValueError):
        audit(frames, **kwargs)


def test_benchmark_records_both_without_changing_outcome_or_resume(monkeypatch, tmp_path):
    class PassThrough:
        def __init__(self, scenario, robot_params, **params):
            self.trajectory = [frame(x, (0, 0, 0.25)) for x in (-1, 1)]
            self.dt = 0.2

        def reset(self, seed):
            return self.trajectory[0], False, {}

        def step(self, command):
            return self.trajectory[1], True, dict(collision=False, reached=True, timeout=False)

    monkeypatch.setattr(benchmark, "Simulator", PassThrough)
    out = tmp_path / "phase7_benchmark"
    args = dict(scenarios=["A"], algorithms=["MPPI"], seeds=[42], out=out)
    row, = benchmark.run_benchmark(**args)
    assert row["outcome"] == "reached" and row["collision"] == row["discrete_collision"] == 0
    assert row["continuous_collision"] == row["continuous_only"] == 1
    assert row["crossing_time_s"] == pytest.approx(0.1)
    path = out / "phase7_benchmark_episodes.csv"
    original = path.read_bytes()
    assert original == (tmp_path / path.name).read_bytes()
    assert not list(tmp_path.rglob("phase5*"))
    saved, = benchmark.run_benchmark(**args)
    assert saved["crossing_min_clearance_m"] == -0.5
    assert path.read_bytes() == original


def test_checkpoint_survives_brief_windows_read_lock(tmp_path, monkeypatch):
    path = tmp_path / "episodes.csv"
    path.write_text("episode\n1\n")
    cls = type(path)
    replace = cls.replace
    attempts = []

    def busy_once(source, target):
        attempts.append(source)
        if len(attempts) == 1:
            assert target.read_text() == "episode\n1\n"
            raise PermissionError
        return replace(source, target)

    monkeypatch.setattr(cls, "replace", busy_once)
    benchmark._write_rows(path, [{"episode": 1}, {"episode": 2}])
    assert len(attempts) == 2 and path.read_text() == "episode\n1\n2\n"


@pytest.mark.parametrize("x, gap", [(-0.45, hypot(0.45, 1 / pi) - 0.5), (0.72, 0.22 - 1 / pi)])
def test_arc_can_reverse_either_chord_classification(x, gap):
    obj = Obstacle(0, 0, 0.25, vx=1, motion="periodic", period=2)
    frames = [Observation(RobotState(x, 1 / pi), (ObstacleState(0, y, 0.25, 0, 0),), (10, 0))
              for y in (0, 2 / pi)]
    chord = audit(frames, dt=1)["continuous_min_clearance_m"]
    refined = refined_clearance(frames, [obj], 1, 0.25)
    assert refined == pytest.approx(gap)
    assert chord * refined < 0
    assert abs(chord - refined) <= interpolation_bound([obj], 1, 1)


def test_exact_turn_vertex_can_be_closer_than_line_segment():
    obj = Obstacle(-1, 0, 0.25, vx=1, motion="sudden_turn", turn_time=1)
    frames = [frame(0, (-1, 0, 0.25)), frame(0, (0, 1, 0.25))]
    assert audit(frames, dt=2)["continuous_collision"] == 0
    assert refined_clearance(frames, [obj], 2, 0.25) == -0.5
    assert interpolation_bound([obj], 2, 2) == pytest.approx(2**-0.5)
    assert interpolation_bound([obj], 0.5, 0.5) == 0


@pytest.mark.parametrize("x, gap", [(-0.45, hypot(0.45, 1 / pi) - 0.5), (0.72, 0.22 - 1 / pi)])
def test_arc_can_reverse_either_chord_classification(x, gap):
    obj = Obstacle(0, 0, 0.25, vx=1, motion="periodic", period=2)
    frames = [Observation(RobotState(x, 1 / pi), (ObstacleState(0, y, 0.25, 0, 0),), (10, 0))
              for y in (0, 2 / pi)]
    chord = audit(frames, dt=1)["continuous_min_clearance_m"]
    refined = refined_clearance(frames, [obj], 1, 0.25)
    assert refined == pytest.approx(gap)
    assert chord * refined < 0
    assert abs(chord - refined) <= interpolation_bound([obj], 1, 1)


def test_exact_turn_vertex_can_be_closer_than_line_segment():
    obj = Obstacle(-1, 0, 0.25, vx=1, motion="sudden_turn", turn_time=1)
    frames = [frame(0, (-1, 0, 0.25)), frame(0, (0, 1, 0.25))]
    assert audit(frames, dt=2)["continuous_collision"] == 0
    assert refined_clearance(frames, [obj], 2, 0.25) == -0.5
    assert interpolation_bound([obj], 2, 2) == pytest.approx(2**-0.5)
    assert interpolation_bound([obj], 0.5, 0.5) == 0
