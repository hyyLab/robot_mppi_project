"""Offline passage labels for transverse rows of static circles."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from environment.simulator import Observation


@dataclass(frozen=True, slots=True)
class Crossing:
    step: int
    gate: int
    kind: str
    offset: float  # Signed metres left of the free interval's midpoint.


def _walls(frame, radius, origin, basis):
    # Group collinear centres by progress along the start-to-goal axis.
    rows = []
    for obj in frame.obstacles:
        if obj.vx == obj.vy == 0:
            x, y = ((obj.x, obj.y) - origin) @ basis
            r = radius + obj.radius
            rows.append((x, y - r, y + r))
    rows.sort()
    start = 0
    while start < len(rows):
        x = rows[start][0]
        end = start + 1
        while end < len(rows) and rows[end][0] - x <= 1e-9:
            end += 1
        # Union the inflated intervals before looking for a single opening.
        spans = sorted((lo, hi) for _, lo, hi in rows[start:end])
        bottom, top = spans[0]
        gaps = []
        for lo, hi in spans[1:]:
            if lo > top:
                gaps.append((top, lo))
            top = max(top, hi)
        if len(gaps) == 1:
            lo, hi = gaps[0]
            # A wide separation (e.g. two arms of a recess) is not a gate.
            if hi - lo <= 2 * radius + 1e-9:
                yield x, bottom, lo, hi, top
        start = end


def crossings(trajectory: Sequence[Observation], radius: float) -> list[Crossing]:
    """Classify every forward wall crossing, including repeated attempts.

    Derive the transverse walls from reset only, independently of the planner.
    Interpolate the executed segment at the row plane. Tangency is allowed.
    This measures where the robot crossed, not swept collision elsewhere.
    """
    frame = trajectory[0]
    origin = np.array([frame.robot.x, frame.robot.y])
    axis = frame.goal - origin
    length = np.linalg.norm(axis)
    if length == 0:
        return []
    basis = np.column_stack((axis, [-axis[1], axis[0]])) / length
    path = np.array([(f.robot.x, f.robot.y) for f in trajectory])
    xs, ys = ((path - origin) @ basis).T
    events = []
    for gate, (x, bottom, lo, hi, top) in enumerate(_walls(frame, radius, origin, basis), 1):
        for i in np.flatnonzero((xs[:-1] < x) & (x <= xs[1:])):
            fraction = (x - xs[i]) / (xs[i + 1] - xs[i])
            y = ys[i] + fraction * (ys[i + 1] - ys[i])
            if lo <= y <= hi:
                kind = "through"
            elif y <= bottom or y >= top:
                kind = "outside"
            else:
                kind = "blocked"
            events.append(Crossing(int(i + 1), gate, kind, float(y - (lo + hi) / 2)))
    return sorted(events, key=lambda event: event.step)
