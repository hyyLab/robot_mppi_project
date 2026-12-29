"""Independent DRPA-inspired local guidance for reactive, path-free navigation."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from environment.robot import RobotParams
from environment.simulator import Observation

from .adaptive_mppi import AdaptiveMPPI, barrier_cost
from .narrow_passage import PassageTracker
from .base import PlanDebug, Rollout, check_count, rollout


def _segment_gaps(start, end, centers, radii):
    """Signed clearance of a straight segment to inflated discs."""
    delta = end - start
    t = np.clip((centers - start) @ delta / max(delta @ delta, 1e-12), 0, 1)
    return np.linalg.norm(centers - start - t[:, None] * delta, axis=1) - radii


def _blocking_cluster(obs: Observation, radius: float):
    """Find the connected wall containing the nearest static blocker."""
    static = [obj for obj in obs.obstacles if obj.vx == obj.vy == 0]
    if not static:
        return None
    centers = np.array([(obj.x, obj.y) for obj in static])
    radii = np.array([obj.radius + radius for obj in static])
    pos = np.array([obs.robot.x, obs.robot.y])
    gaps = np.linalg.norm(centers - pos, axis=1) - radii
    blocked = _segment_gaps(pos, np.asarray(obs.goal), centers, radii) <= 0
    if not np.any(blocked & (gaps <= 1.0)):
        return None
    nearest = np.argmin(np.where(blocked, gaps, np.inf))
    connected = np.zeros(len(static), dtype=bool)
    connected[nearest] = True
    pending = [nearest]
    while pending:
        i = pending.pop()
        touching = np.linalg.norm(centers - centers[i], axis=1) <= radii + radii[i]
        pending.extend(np.flatnonzero(touching & ~connected))
        connected |= touching
    return centers[connected], radii[connected]


def _guides(pos, goal, centers, radii, margin):
    """Retreat if necessary, round the nearer flank, then pass the far edge."""
    forward = goal - pos
    forward /= np.linalg.norm(forward)
    basis = np.column_stack((forward, [-forward[1], forward[0]]))
    local = (centers - pos) @ basis
    rear, right = np.min(local - radii[:, None], axis=0) - margin
    front, left = np.max(local + radii[:, None], axis=0) + margin
    side = left if abs(left) <= abs(right) else right
    rear = min(rear, 0.0)
    points = [(rear, side), (front, side)]
    if rear < -margin:
        points.insert(0, (rear, 0.0))
    return deque(tuple(pos + basis @ point) for point in points)


class DRPAMPPI(AdaptiveMPPI):
    """Require both sustained lack of progress and a confined predicted tail.

    Only a nearby static blockage activates the detour. A transient wait for
    moving traffic is not sufficient. No map, route or future truth is read.
    """

    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, escape_enabled: bool = True, adaptive_exploration: bool = False,
        progress_window: int = 20, min_progress: float = 0.10,
        trap_radius: float = 0.20, guide_margin: float = 0.60,
        repulsion_weight: float = 1.5, escape_timeout: int = 360,
        narrow_guidance: bool = False, narrow_barrier: bool = False, **kwargs,
    ):
        super().__init__(robot_params, dt, rng, adaptive_exploration=adaptive_exploration, **kwargs)
        if not isinstance(escape_enabled, bool):
            raise ValueError("escape_enabled must be boolean")
        check_count(progress_window, "progress_window", 2)
        check_count(escape_timeout, "escape_timeout")
        for value in (min_progress, trap_radius, guide_margin):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("progress and distance thresholds must be positive and finite")
        if not np.isfinite(repulsion_weight) or repulsion_weight < 0:
            raise ValueError("repulsion_weight must be finite and nonnegative")
        if not isinstance(narrow_guidance, bool) or not isinstance(narrow_barrier, bool):
            raise ValueError("narrow_guidance and narrow_barrier must be boolean")
        self.narrow_guidance = narrow_guidance and escape_enabled
        self.narrow_barrier = narrow_barrier and adaptive_exploration
        self.narrow = (PassageTracker(robot_params.radius, self.barrier_margin)
                       if self.narrow_guidance or self.narrow_barrier else None)
        self.relaxed_samples = 0
        self.escape_enabled = escape_enabled
        self.min_progress = min_progress
        self.trap_radius = trap_radius
        self.guide_margin = guide_margin
        self.repulsion_weight = repulsion_weight
        self.escape_timeout = escape_timeout
        self._distances = deque(maxlen=progress_window + 1)
        self._targets = deque()
        self._cluster = None
        self._age = 0
        self.local_minimum = None
        self.escape_count = self.recovery_count = self.abort_count = 0

    @property
    def escape_target(self) -> tuple[float, float] | None:
        if self._targets:
            return self._targets[0]
        return self.narrow.target if self.narrow_guidance else None

    def _advance(self, pos: np.ndarray, goal: np.ndarray) -> None:
        self._age += 1
        centers, radii = self._cluster
        clear = np.all(_segment_gaps(pos, goal, centers, radii) >= 0.20)
        if clear or self._age >= self.escape_timeout:
            if clear:
                self.recovery_count += 1
            else:
                self.abort_count += 1
            self._targets.clear()
            self._cluster = self.local_minimum = None
            self._distances.clear()
        elif len(self._targets) > 1 and np.linalg.norm(pos - self.escape_target) <= 0.55:
            self._targets.popleft()

    def _update_guidance(self, obs: Observation) -> None:
        pos, goal = np.array([obs.robot.x, obs.robot.y], dtype=float), np.asarray(obs.goal)
        if self._targets:
            self._advance(pos, goal)
            return
        distance = np.linalg.norm(goal - pos)
        self._distances.append(distance)
        if distance <= 0.25 or len(self._distances) < self._distances.maxlen:
            return
        if self._distances[0] - min(self._distances) >= self.min_progress:
            return
        predicted = rollout(obs.robot, self.mean[None], self.dt, self.params).xy[0]
        if len(predicted) < 2:
            return
        tail = predicted[-max(2, (len(predicted) + 1) // 2):]
        if np.linalg.norm(tail - tail[0], axis=1).mean() > self.trap_radius:
            return
        cluster = _blocking_cluster(obs, self.params.radius)
        if cluster is None:
            return
        self._cluster = cluster
        self.local_minimum = tail.mean(axis=0)
        self._targets = _guides(pos, goal, *cluster, self.guide_margin)
        self._age = 0
        self.escape_count += 1

    def plan(self, obs: Observation) -> tuple[tuple[float, float], PlanDebug]:
        # Never interrupt a committed flank detour. Barrier-only keeps the
        # original progress detector and goals even while tracking a gap.
        if self.narrow is not None:
            self.relaxed_samples = 0
            if not self._targets or not self.narrow_guidance:
                self.narrow.update(obs)
            else:
                self.narrow.event = "idle"
        if self.narrow_guidance and self.narrow.gate is not None:
            self._distances.clear()
        elif self.escape_enabled:
            self._update_guidance(obs)
        return super().plan(obs)

    def _barrier_cost(self, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        if not self.narrow_barrier or self.narrow.gate is None:
            return super()._barrier_cost(paths, gaps)
        # The MPPI nearest-gap, penetration and MC costs always see the raw gaps.
        mask = self.narrow.gate.mask(paths.xy, gaps)
        mask &= (gaps < self.barrier_margin) & (gaps.min(axis=1, keepdims=True) >= 0)
        self.relaxed_samples = int(mask.sum())
        return barrier_cost(gaps, self.barrier_margin, relaxed=mask)

    def _costs(self, obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        if self.escape_target is None:
            return super()._costs(obs, paths, gaps)
        guided = replace(obs, goal=self.escape_target)
        costs = super()._costs(guided, paths, gaps)
        if not self._targets:
            return costs
        separation = np.linalg.norm(paths.xy[:, -1] - self.local_minimum, axis=1)
        return costs + self.repulsion_weight * np.maximum(1.5 - separation, 0)
