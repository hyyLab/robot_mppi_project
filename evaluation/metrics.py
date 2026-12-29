"""Episode-level navigation, safety, smoothness and compute metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import hypot
from typing import Any

import numpy as np

from environment.simulator import Observation, check_collision


def _frames(frames: Sequence[Observation] | Iterable[Observation]) -> tuple[Observation, ...]:
    result = tuple(frames)
    if not result:
        raise ValueError("frames must contain at least the reset frame")
    return result


def _values(values: Iterable[Any]) -> np.ndarray:
    result = np.asarray([float(v) for v in values if v is not None], dtype=float)
    return result[np.isfinite(result)]


def _p95(values: np.ndarray) -> float:
    return float(np.percentile(values, 95)) if values.size else 0.0


def compute_episode_metrics(
    frames: Sequence[Observation] | Iterable[Observation],
    info: dict[str, bool] | None = None,
    diagnostics: Sequence[Any] | Iterable[Any] = (),
    plan_times: Sequence[float] | Iterable[float] = (),
    *,
    dt: float = 0.05,
    robot_radius: float = 0.25,
    risk_threshold: float = 0.05,
    wall_time_s: float | None = None,
    samples_per_update: Sequence[float] | Iterable[float] | None = None,
    plan_times_unit: str = "seconds",
) -> dict[str, Any]:
    """Compute the complete metric vector for one simulator trajectory.

    Frames includes the reset frame. Plan times is in seconds by default.
    Pass plan_times_unit='milliseconds' for benchmark timers. Real collision
    flags are computed from frames and remain distinct from predicted
    probabilities returned by a planner.
    """
    frames = _frames(frames)
    diagnostics = tuple(diagnostics)
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if not np.isfinite(robot_radius) or robot_radius < 0:
        raise ValueError("robot_radius must be finite and nonnegative")
    if not 0 <= risk_threshold <= 1 or not np.isfinite(risk_threshold):
        raise ValueError("risk_threshold must be in [0, 1]")
    times = _values(plan_times)
    if plan_times_unit.lower().startswith("milli"):
        timing_ms = times
    elif plan_times_unit.lower().startswith("sec"):
        timing_ms = times * 1000.0
    else:
        raise ValueError("plan_times_unit must be seconds or milliseconds")
    positions = np.asarray([(f.robot.x, f.robot.y) for f in frames], dtype=float)
    path_length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    n_updates = max(0, len(frames) - 1)
    controls = np.asarray([(f.robot.v, f.robot.w) for f in frames], dtype=float)
    delta = np.diff(controls, axis=0)
    dv, dw = (np.abs(delta[:, i]) for i in range(2)) if len(delta) else (np.empty(0), np.empty(0))
    acceleration = delta / dt if len(delta) else np.empty((0, 2))
    curvature = np.divide(controls[:, 1], controls[:, 0], out=np.zeros(len(controls)),
                          where=np.abs(controls[:, 0]) > 1e-9)
    curvature_change = np.abs(np.diff(curvature)) if len(curvature) > 1 else np.empty(0)
    gaps = [hypot(f.robot.x - obj.x, f.robot.y - obj.y) - (robot_radius + obj.radius)
            for f in frames for obj in f.obstacles]
    min_clearance = float(min(gaps, default=np.inf))
    info = dict(info or {})
    collision_flags = [check_collision(f.robot, f.obstacles, robot_radius) for f in frames]
    actual_collision_count = int(sum(collision_flags))
    collision = bool(info.get("collision", collision_flags[-1]))
    reached = bool(info.get("reached", False))
    timeout = bool(info.get("timeout", not collision and not reached))
    outcome = "collision" if collision else "reached" if reached else "timeout"
    probabilities = _values(getattr(d, "predicted_collision_probability", None) for d in diagnostics)
    predicted_gaps = _values(getattr(d, "predicted_min_clearance", None) for d in diagnostics)
    risk_counts = np.asarray([getattr(d, "risk_evaluations", 0) for d in diagnostics], dtype=float)
    samples = (_values(samples_per_update) if samples_per_update is not None else
               _values(getattr(d, "num_samples", 0) for d in diagnostics))
    accelerations_abs = np.abs(acceleration)
    result: dict[str, Any] = {
        "outcome": outcome, "reached": int(reached), "collision": int(collision), "timeout": int(timeout),
        "steps": int(n_updates), "task_completion_time_steps": int(n_updates),
        "task_completion_time_s": float(n_updates * dt), "sim_time_s": float(n_updates * dt),
        "task_completion_time_wall_s": float(wall_time_s) if wall_time_s is not None else np.nan,
        "path_length_m": path_length,
        "mean_speed_m_s": float(path_length / (n_updates * dt)) if n_updates else 0.0,
        "min_clearance_m": min_clearance, "actual_collision_count": actual_collision_count,
        "predicted_collision_steps": int(np.sum(predicted_gaps < 0)),
        "mean_predicted_probability": float(np.mean(probabilities)) if probabilities.size else np.nan,
        "std_predicted_probability": float(np.std(probabilities, ddof=1)) if probabilities.size > 1 else 0.0,
        "max_predicted_probability": float(np.max(probabilities)) if probabilities.size else np.nan,
        "fraction_over_threshold": float(np.mean(probabilities > risk_threshold)) if probabilities.size else 0.0,
        "risk_threshold": float(risk_threshold),
        "delta_v_mean": float(np.mean(dv)) if dv.size else 0.0, "delta_v_total": float(np.sum(dv)) if dv.size else 0.0,
        "delta_w_mean": float(np.mean(dw)) if dw.size else 0.0, "delta_w_total": float(np.sum(dw)) if dw.size else 0.0,
        "control_acceleration_v_mean": float(np.mean(accelerations_abs[:, 0])) if len(accelerations_abs) else 0.0,
        "control_acceleration_w_mean": float(np.mean(accelerations_abs[:, 1])) if len(accelerations_abs) else 0.0,
        "control_acceleration_mean": float(np.mean(np.linalg.norm(acceleration, axis=1))) if len(acceleration) else 0.0,
        "curvature_change_mean": float(np.mean(curvature_change)) if curvature_change.size else 0.0,
        "curvature_change_total": float(np.sum(curvature_change)) if curvature_change.size else 0.0,
        "planning_time_mean_ms": float(np.mean(timing_ms)) if timing_ms.size else 0.0,
        "planning_time_p95_ms": _p95(timing_ms), "planning_time_max_ms": float(np.max(timing_ms)) if timing_ms.size else 0.0,
        "plan_mean_ms": float(np.mean(timing_ms)) if timing_ms.size else 0.0,
        "plan_p95_ms": _p95(timing_ms), "plan_max_ms": float(np.max(timing_ms)) if timing_ms.size else 0.0,
        "samples_per_update_mean": float(np.mean(samples)) if samples.size else 0.0,
        "samples_per_update_min": float(np.min(samples)) if samples.size else 0.0,
        "samples_per_update_max": float(np.max(samples)) if samples.size else 0.0,
        "risk_evaluations": int(np.sum(risk_counts)),
        "risk_evaluations_mean": float(np.mean(risk_counts)) if risk_counts.size else 0.0,
        "episode_wall_s": float(wall_time_s) if wall_time_s is not None else np.nan,
    }
    return result


def evaluate_episode(*args, plan_times_ms=(), **kwargs) -> dict[str, Any]:
    """Convenience wrapper accepting benchmark timers in milliseconds."""
    return compute_episode_metrics(*args, plan_times=plan_times_ms,
                                   plan_times_unit="milliseconds", **kwargs)


episode_metrics = compute_episode_metrics
compute_metrics = compute_episode_metrics

__all__ = ["compute_episode_metrics", "compute_metrics", "episode_metrics", "evaluate_episode"]
