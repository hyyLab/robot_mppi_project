"""Offline swept-circle audit of synchronized simulator observations."""

from __future__ import annotations

from collections.abc import Iterable
from math import hypot, inf, isfinite, sqrt, tau

import numpy as np

from environment.obstacles import Obstacle
from environment.simulator import Observation


def continuous_collision_metrics(
    frames: Iterable[Observation], *, dt: float = 0.05, robot_radius: float = 0.25,
) -> dict[str, float | int | None]:
    """Check the executed trajectory, assuming linear motion between samples.

    Simulator obstacle indices and radii are fixed for the entire episode.
    Times refer to closest approach (earliest in case of a tie), not entry.
    A crossing has clear endpoints for that obstacle. It can precede a later
    discrete collision, so continuous_only is a separate episode-level flag.
    """
    if not isfinite(dt) or dt <= 0 or not isfinite(robot_radius) or robot_radius < 0:
        raise ValueError("dt must be positive and robot_radius nonnegative, both finite")
    previous = None
    best_gap = crossing_gap = inf
    best_time = best_distance = crossing_time = crossing_index = None
    discrete = False
    for step, frame in enumerate(frames):
        if previous is not None and len(frame.obstacles) != len(previous.obstacles):
            raise ValueError("obstacle count must stay constant")
        for index, obstacle in enumerate(frame.obstacles):
            x = frame.robot.x - obstacle.x
            y = frame.robot.y - obstacle.y
            radius = robot_radius + obstacle.radius
            if not all(map(isfinite, (x, y, radius))) or obstacle.radius < 0:
                raise ValueError("invalid obstacle position or radius")
            distance = hypot(x, y)
            hit = distance < radius
            discrete |= hit
            if previous is not None:
                start = previous.obstacles[index]
                if start.radius != obstacle.radius:
                    raise ValueError("obstacle radii must stay constant")
                x0 = previous.robot.x - start.x
                y0 = previous.robot.y - start.y
                dx, dy = x - x0, y - y0
                # Endpoints are scored directly, including zero relative motion.
                length_sq = dx * dx + dy * dy
                projection = -(x0 * dx + y0 * dy)
                if 0 < projection < length_sq:
                    u = projection / length_sq
                    closest = hypot(x0 + u * dx, y0 + u * dy)
                    gap = closest - radius
                    time = (step - 1 + u) * dt
                    if gap < best_gap:
                        best_gap, best_time, best_distance = gap, time, closest
                    if gap < min(0, crossing_gap) and not hit and hypot(x0, y0) >= radius:
                        crossing_gap, crossing_time, crossing_index = gap, time, index
            if distance - radius < best_gap:
                best_gap, best_time, best_distance = distance - radius, step * dt, distance
        previous = frame
    if previous is None:
        raise ValueError("frames must contain at least the reset frame")
    continuous = best_gap < 0
    return {
        "discrete_collision": int(discrete),
        "continuous_collision": int(continuous),
        "continuous_only": int(continuous and not discrete),
        "continuous_min_clearance_m": best_gap,
        "continuous_min_time_s": best_time,
        "continuous_distance_at_min_m": best_distance,
        "interframe_crossing": int(crossing_time is not None),
        "crossing_time_s": crossing_time,
        "crossing_min_clearance_m": crossing_gap if crossing_time is not None else None,
        "crossing_obstacle_index": crossing_index,
    }


def interpolation_bound(obstacles: Iterable[Obstacle], dt: float, end: float) -> float:
    """Upper bound on obstacle position error from one chord per step.

    Periodic motion has acceleration magnitude speed * angular frequency.
    A right-angle turn has its largest deviation at the velocity change.
    All other simulator models translate linearly during each Euler step.
    """
    bound = 0.0
    for obj in obstacles:
        speed = hypot(obj.vx, obj.vy)
        if obj.motion == "periodic":
            bound = max(bound, speed * tau / obj.period * dt**2 / 8)
        elif obj.motion == "sudden_turn" and obj.turn_time < end:
            u = (obj.turn_time / dt) % 1
            bound = max(bound, sqrt(2) * speed * dt * u * (1 - u))
    return bound


def refined_clearance(frames, obstacles, dt, robot_radius, *, substeps=1000) -> float:
    """Recheck close calls offline with circular arcs and exact turn vertices.

    Use the recorded positions for stochastic tracks. Only periodic motion
    needs subdivision. Never regenerate random increments at a different dt.
    """
    if substeps < 1:
        raise ValueError("substeps must be positive")
    times = np.arange(len(frames)) * dt
    robot = np.array([(frame.robot.x, frame.robot.y) for frame in frames])
    best = inf
    for j, obj in enumerate(obstacles):
        t = times
        if obj.motion == "periodic":
            t = np.linspace(0, times[-1], (len(times) - 1) * substeps + 1)
            omega = tau / obj.period
            c, s = np.cos(omega * t), np.sin(omega * t)
            x = obj.x + (s * obj.vx + (c - 1) * obj.vy) / omega
            y = obj.y + ((1 - c) * obj.vx + s * obj.vy) / omega
        else:
            x, y = np.array([(f.obstacles[j].x, f.obstacles[j].y) for f in frames], dtype=float).T
            if obj.motion == "sudden_turn" and obj.turn_time < times[-1]:
                k = np.searchsorted(times, obj.turn_time)
                t = np.insert(times, k, obj.turn_time)
                x = np.insert(x, k, obj.x + obj.vx * obj.turn_time)
                y = np.insert(y, k, obj.y + obj.vy * obj.turn_time)
        rx = np.interp(t, times, robot[:, 0]) - x
        ry = np.interp(t, times, robot[:, 1]) - y
        dx, dy = np.diff(rx), np.diff(ry)
        denom = dx**2 + dy**2
        dot = rx[:-1] * dx + ry[:-1] * dy
        u = np.clip(np.divide(-dot, denom, out=np.zeros_like(dot), where=denom > 0), 0, 1)
        distance = np.hypot(rx[:-1] + u * dx, ry[:-1] + u * dy)
        best = min(best, distance.min(initial=hypot(rx[-1], ry[-1])) - (robot_radius + obj.radius))
    return float(best)
