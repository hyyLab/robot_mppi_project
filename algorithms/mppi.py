"""Fixed-noise model predictive path integral controller for the phase-two robot."""

import numpy as np

from environment.robot import RobotParams
from environment.simulator import Observation

from .base import PlanDebug, Planner, Rollout, check_count, clearance, rollout


def softmax_weights(costs: np.ndarray, temperature: float) -> np.ndarray:
    """At least one exponential is one, even when absolute costs are large."""
    weights = np.exp((costs.min() - costs) / temperature)
    return weights / weights.sum()


def trajectory_cost(obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
    """Terminal and running goal distance, obstacle proximity and actuator changes."""
    distance = np.linalg.norm(paths.xy - obs.goal, axis=2)
    nearest = gaps.min(axis=1)
    change = np.diff(paths.controls, axis=1)
    initial = paths.controls[:, 0] - (obs.robot.v, obs.robot.w)
    smoothness = (change ** 2).sum(axis=(1, 2)) + (initial ** 2).sum(axis=1)
    return (
        7 * distance[:, -1] + 3 * distance.mean(axis=1)
        + 24 * np.maximum(0.38 - nearest, 0) ** 2 + 90 * (nearest < 0)
        + 0.6 * smoothness
    )


class MPPI(Planner):
    def __init__(
        self, robot_params: RobotParams, dt: float, rng: np.random.Generator,
        *, horizon: int = 40, num_samples: int = 153, temperature: float = 0.5,
        noise_sigma: tuple[float, float] = (0.45, 0.85), noise_block: int = 8,
    ):
        super().__init__(robot_params, dt, rng)
        check_count(horizon, "horizon")
        check_count(num_samples, "num_samples")
        check_count(noise_block, "noise_block")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        sigma = np.array(noise_sigma, dtype=float)
        if sigma.shape != (2,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("noise_sigma must have two positive finite values")
        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = temperature
        self.noise_sigma = sigma
        self.noise_block = noise_block
        self.mean = np.tile([0.8 * robot_params.max_v, 0.0], (horizon, 1))

    @property
    def sampling_sigma(self) -> np.ndarray:
        return self.noise_sigma

    def _sample(self) -> np.ndarray:
        # A fixed correlation length avoids cancelling most of the perturbation
        # at the acceleration limits. A block of one gives independent steps.
        block = min(self.noise_block, self.horizon)
        count = (self.horizon + block - 1) // block
        noise = self.rng.normal(scale=self.sampling_sigma, size=(self.num_samples, count, 2))
        return self.mean + np.repeat(noise, block, axis=1)[:, :self.horizon]

    def _costs(self, obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        return trajectory_cost(obs, paths, gaps)

    def _debug(self, obs: Observation, plan: Rollout) -> PlanDebug:
        gap = clearance(plan.xy, obs.obstacles, self.dt, self.params.radius).min()
        return PlanDebug(self.num_samples, float(gap))

    def plan(self, obs: Observation) -> tuple[tuple[float, float], PlanDebug]:
        paths = rollout(obs.robot, self._sample(), self.dt, self.params)
        gaps = clearance(paths.xy, obs.obstacles, self.dt, self.params.radius)
        weights = softmax_weights(self._costs(obs, paths, gaps), self.temperature)

        # Use the effective perturbations after projection. A convex average
        # respects the velocity and acceleration bounds for the entire sequence.
        updated = np.einsum("n,nhd->hd", weights, paths.controls)
        plan = rollout(obs.robot, updated[None], self.dt, self.params)
        debug = self._debug(obs, plan)
        v, w = plan.controls[0, 0]
        self.mean[:-1] = plan.controls[0, 1:]
        self.mean[-1] = plan.controls[0, -1]
        return (float(v), float(w)), debug
