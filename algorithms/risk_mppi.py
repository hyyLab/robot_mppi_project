"""Independent DRA-MPPI-inspired baseline with fixed Monte Carlo world samples."""

import numpy as np
from scipy.spatial.distance import cdist

from environment.obstacles import ObstacleState
from environment.robot import RobotParams
from environment.simulator import Observation

from .base import PlanDebug, Rollout, check_count
from .mppi import MPPI


def collision_probability(
    xy: np.ndarray, obstacles: tuple[ObstacleState, ...], dt: float, radius: float,
    rng: np.random.Generator, mc_samples: int, velocity_sigma: float,
) -> np.ndarray:
    """Estimate P(any contact with penetration in steps 1..H) for each path.

    Each column is a complete world, shared across candidates. A moving circle
    has a constant Gaussian velocity error within that world. A stationary
    observation is treated as a point mass. No simulator tracks are needed.
    """
    hits = np.zeros((len(xy), mc_samples), dtype=bool)
    times = dt * np.arange(1, xy.shape[1] + 1)
    for obj in obstacles:
        limit = (radius + obj.radius) ** 2
        if obj.vx == obj.vy == 0:
            squared = (xy[:, :, 0] - obj.x) ** 2 + (xy[:, :, 1] - obj.y) ** 2
            hits |= (squared < limit).any(axis=1, keepdims=True)
            continue
        velocity = rng.normal(0, velocity_sigma, size=(mc_samples, 2)) + (obj.vx, obj.vy)
        future = (obj.x, obj.y) + times[:, None, None] * velocity
        # Keep only an N x M distance buffer per time step, including the
        # full fixed set of samples even for paths that have already hit.
        for k, centers in enumerate(future):
            hits |= cdist(xy[:, k], centers, metric="sqeuclidean") < limit
    return hits.mean(axis=1)


def risk_penalty(
    probability: np.ndarray, threshold: float, soft_weight: float, hard_weight: float
) -> np.ndarray:
    return soft_weight * probability + hard_weight * (probability > threshold)


class RiskMPPI(MPPI):
    """MPPI with a path-level joint event instead of per-step spatial integration."""

    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, risk_rng: np.random.Generator | None = None, mc_samples: int = 64,
        velocity_sigma: float = 0.12, collision_threshold: float = 0.05,
        soft_weight: float = 12.0, hard_weight: float = 18.0, **kwargs,
    ):
        super().__init__(robot_params, dt, rng, **kwargs)
        check_count(mc_samples, "mc_samples")
        if not 0 <= collision_threshold <= 1:
            raise ValueError("collision_threshold must be in [0, 1]")
        for value in (velocity_sigma, soft_weight, hard_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("noise and risk weights must be finite and nonnegative")
        if risk_rng is None:
            risk_rng = np.random.default_rng(rng.integers(2**63))
        self.risk_rng = risk_rng
        self.mc_samples = mc_samples
        self.velocity_sigma = velocity_sigma
        self.collision_threshold = collision_threshold
        self.soft_weight = soft_weight
        self.hard_weight = hard_weight

    def _probability(self, obs: Observation, xy: np.ndarray) -> np.ndarray:
        return collision_probability(
            xy, obs.obstacles, self.dt, self.params.radius, self.risk_rng,
            self.mc_samples, self.velocity_sigma,
        )

    def _costs(self, obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        probability = self._probability(obs, paths.xy)
        return super()._costs(obs, paths, gaps) + risk_penalty(
            probability, self.collision_threshold, self.soft_weight, self.hard_weight
        )

    def _debug(self, obs: Observation, plan: Rollout) -> PlanDebug:
        # A weighted average may violate the threshold even if its inputs do
        # not. Check the resulting sequence with a fresh set of worlds.
        gap = super()._debug(obs, plan).predicted_min_clearance
        probability = self._probability(obs, plan.xy)[0]
        return PlanDebug(self.num_samples, gap, float(probability),
                         (self.num_samples + 1) * self.mc_samples)
