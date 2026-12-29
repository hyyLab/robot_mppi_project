"""Independent DBaS-inspired exploration heuristic, without a safety guarantee."""

from __future__ import annotations

import numpy as np

from environment.robot import RobotParams
from environment.simulator import Observation

from .base import PlanDebug, Rollout, clearance, rollout
from .mppi import MPPI


def barrier_cost(gaps: np.ndarray, margin: float, *, relaxed=None) -> np.ndarray:
    """Mean squared proximity per path, finite even for penetration."""
    penalty = np.maximum(0.0, 1.0 - gaps / margin) ** 2
    if relaxed is not None:
        penalty[relaxed] *= .25
    return np.mean(penalty, axis=1)


class AdaptiveMPPI(MPPI):
    """Scale proposal covariance using the warm start's closest predicted gap.

    The score measures geometric proximity, not a collision probability.
    Disabling the extension also removes its additional proximity cost.
    """

    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, adaptive_exploration: bool = True, exploration_distance: float = 0.8,
        variance_limits: tuple[float, float] = (0.5, 2.0),
        barrier_margin: float = 0.38, barrier_weight: float = 4.0, **kwargs,
    ):
        super().__init__(robot_params, dt, rng, **kwargs)
        if not isinstance(adaptive_exploration, bool):
            raise ValueError("adaptive_exploration must be boolean")
        for value in (exploration_distance, barrier_margin):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("exploration_distance and barrier_margin must be positive and finite")
        if not np.isfinite(barrier_weight) or barrier_weight < 0:
            raise ValueError("barrier_weight must be finite and nonnegative")
        low, high = variance_limits
        if not (0 < low <= 1 <= high and np.isfinite(high)):
            raise ValueError("variance_limits must be finite with 0 < low <= 1 <= high")
        self.adaptive_exploration = adaptive_exploration
        self.exploration_distance = exploration_distance
        self.variance_limits = (low, high)
        self.barrier_margin = barrier_margin
        self.barrier_weight = barrier_weight
        self.last_nominal_gap: float | None = None
        self.last_variance_scale = 1.0

    @property
    def sampling_variance(self) -> np.ndarray:
        """Diagonal of the Gaussian proposal covariance, before actuator limits."""
        return self.noise_sigma ** 2 * self.last_variance_scale

    def plan(self, obs: Observation) -> tuple[tuple[float, float], PlanDebug]:
        self.last_nominal_gap = None
        self.last_variance_scale = 1.0
        if self.adaptive_exploration:
            nominal = rollout(obs.robot, self.mean[None], self.dt, self.params)
            gaps = clearance(nominal.xy, obs.obstacles, self.dt, self.params.radius)
            self.last_nominal_gap = float(gaps.min())
            proximity = np.clip(1 - self.last_nominal_gap / self.exploration_distance, 0, 1)
            low, high = self.variance_limits
            self.last_variance_scale = float(low + (high - low) * proximity)
        return super().plan(obs)

    @property
    def sampling_sigma(self) -> np.ndarray:
        # Scale standard deviations by the square root, never compound across steps.
        return self.noise_sigma * np.sqrt(self.last_variance_scale)

    def _barrier_cost(self, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        return barrier_cost(gaps, self.barrier_margin)

    def _costs(self, obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        costs = super()._costs(obs, paths, gaps)
        if self.adaptive_exploration and self.barrier_weight:
            costs += self.barrier_weight * self._barrier_cost(paths, gaps)
        return costs
