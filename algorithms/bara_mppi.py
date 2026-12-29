"""Budget-aware risk-adaptive MPPI (BARA-MPPI).

The default is phase-four threshold budgeting. Adaptive exploration and
temporary escape guidance are independent opt-ins on the same MPPI rollout.
"""

from __future__ import annotations

import numpy as np

from environment.robot import RobotParams
from environment.simulator import Observation
from risk.adaptive_mc import AdaptiveMCEvaluator, AdaptiveMCResult

from .base import PlanDebug, Rollout, clearance
from .drpa_mppi import DRPAMPPI
from .risk_mppi import risk_penalty


STRATEGIES = ("uniform", "threshold", "boundary", "influence")


def _validate_strategy(strategy: str) -> str:
    aliases = {
        "early_stop": "threshold",
        "threshold_near": "boundary",
        "influence_first_control": "influence",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in STRATEGIES:
        raise ValueError(f"budget_strategy must be one of {STRATEGIES}")
    return strategy


class BARAMPPI(DRPAMPPI):
    """MPPI with conservative adaptive Monte Carlo risk budgeting."""

    shared_worlds = False

    def __init__(
        self,
        robot_params: RobotParams,
        dt: float,
        rng: np.random.Generator,
        *,
        risk_rng: np.random.Generator | None = None,
        risk_budget_enabled: bool = True,
        adaptive_exploration: bool = False,
        escape_enabled: bool = False,
        budget_strategy: str = "threshold",
        confidence: float = 0.95,
        mc_checkpoints: tuple[int, ...] = (128, 384, 1024),
        velocity_sigma: float = 0.12,
        collision_threshold: float = 0.05,
        soft_weight: float = 12.0,
        hard_weight: float = 18.0,
        geometry_screen: bool = True,
        **kwargs,
    ):
        super().__init__(robot_params, dt, rng, adaptive_exploration=adaptive_exploration,
                         escape_enabled=escape_enabled, **kwargs)
        if not isinstance(risk_budget_enabled, bool):
            raise ValueError("risk_budget_enabled must be boolean")
        self.risk_budget_enabled = risk_budget_enabled
        self.budget_strategy = _validate_strategy(budget_strategy)
        self.collision_threshold = float(collision_threshold)
        if not 0 <= self.collision_threshold <= 1 or not np.isfinite(self.collision_threshold):
            raise ValueError("collision_threshold must be in [0, 1]")
        for value in (velocity_sigma, soft_weight, hard_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("risk parameters must be finite and nonnegative")
        self.velocity_sigma = float(velocity_sigma)
        self.soft_weight = float(soft_weight)
        self.hard_weight = float(hard_weight)
        self.geometry_screen = bool(geometry_screen)
        if risk_rng is None:
            # Derive a separate stream without shifting the proposal draws.
            risk_rng = rng.spawn(1)[0]
        if not isinstance(risk_rng, np.random.Generator):
            raise TypeError("risk_rng must be a numpy.random.Generator")
        self.risk_rng = risk_rng
        self.risk_evaluator = AdaptiveMCEvaluator(
            threshold=self.collision_threshold,
            confidence=confidence,
            checkpoints=mc_checkpoints,
            velocity_sigma=self.velocity_sigma,
            rng=self.risk_rng, shared_worlds=self.shared_worlds,
        )
        self.last_risk_result: AdaptiveMCResult | None = None
        self.last_output_risk_result: AdaptiveMCResult | None = None
        self.last_candidate_costs: np.ndarray | None = None
        self.last_plan_xy: np.ndarray | None = None

    def _influence_function(self, base_cost: np.ndarray, controls: np.ndarray):
        """Return first-control sensitivity to each arm's risk interval.

        This recomputes the normalized MPPI action for the lower and upper
        endpoint of one candidate at a time, matching the offline study's
        influence score.  It changes scheduling only, never the risk estimate.
        """
        scale = np.array([self.params.max_v, self.params.max_w], dtype=float)

        def score(probability: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
            base_risk = risk_penalty(probability, self.collision_threshold,
                                     self.soft_weight, self.hard_weight)
            current = np.exp((-(base_cost + base_risk - np.min(base_cost + base_risk))) /
                             self.temperature)
            numerator = current @ controls[:, 0]
            total = current.sum()
            scores = np.zeros(len(base_cost), dtype=float)
            for i in range(len(scores)):
                actions = []
                for endpoint in (lower[i], upper[i]):
                    changed = risk_penalty(np.array([endpoint]), self.collision_threshold,
                                           self.soft_weight, self.hard_weight)[0]
                    weight = np.exp((-(base_cost[i] + changed - np.min(base_cost + base_risk))) /
                                    self.temperature)
                    actions.append((numerator + (weight - current[i]) * controls[i, 0]) /
                                   (total + weight - current[i]))
                scores[i] = np.linalg.norm((actions[1] - actions[0]) / scale)
            return scores

        return score

    def _evaluate_risk(
        self, obs: Observation, paths: Rollout, gaps: np.ndarray, base_cost: np.ndarray
    ) -> AdaptiveMCResult:
        priority_fn = None
        if self.budget_strategy == "influence":
            priority_fn = self._influence_function(base_cost, paths.controls)
        result = self.risk_evaluator.evaluate(
            paths.xy,
            obs.obstacles,
            dt=self.dt,
            radius=self.params.radius,
            strategy=self.budget_strategy,
            priority_fn=priority_fn,
            geometry=self.geometry_screen,
        )
        self.last_risk_result = result
        return result

    def _costs(self, obs: Observation, paths: Rollout, gaps: np.ndarray) -> np.ndarray:
        base_cost = super()._costs(obs, paths, gaps)
        self.last_candidate_costs = base_cost
        if not self.risk_budget_enabled:
            self.last_risk_result = None
            return base_cost
        result = self._evaluate_risk(obs, paths, gaps, base_cost)
        # A trajectory is charged using its confidence upper bound.  This is
        # the conservative direction when a confidence interval is unresolved.
        return base_cost + risk_penalty(
            result.upper, self.collision_threshold, self.soft_weight, self.hard_weight
        )

    def _debug(self, obs: Observation, plan: Rollout) -> PlanDebug:
        self.last_plan_xy = plan.xy.copy()
        if not self.risk_budget_enabled:
            self.last_output_risk_result = None
            return super()._debug(obs, plan)
        gap = clearance(plan.xy, obs.obstacles, self.dt, self.params.radius).min()
        output = self.risk_evaluator.evaluate(
            plan.xy, obs.obstacles, dt=self.dt, radius=self.params.radius,
            strategy="threshold", geometry=self.geometry_screen,
        )
        self.last_output_risk_result = output
        estimate = output.estimates[0]
        evaluations = (self.last_risk_result.total_risk_evaluations if self.last_risk_result else 0)
        evaluations += output.total_risk_evaluations
        return PlanDebug(
            self.num_samples,
            float(gap),
            float(estimate.probability),
            int(evaluations),
        )

    @property
    def last_step_samples(self) -> np.ndarray:
        """Candidate sample counts for the most recent plan call."""
        if self.last_risk_result is None:
            return np.empty(0, dtype=int)
        return self.last_risk_result.samples.copy()


class BARALite(BARAMPPI):
    """Full guidance and exploration with at most one 128-world risk batch.

    The geometric screen uses the single velocity error over the horizon.
    Remaining candidates share worlds and receive single-look upper bounds.
    The weighted plan is checked separately with the same risk policy.
    """

    shared_worlds = True

    def __init__(self, robot_params: RobotParams, dt: float, rng: np.random.Generator, **kwargs):
        super().__init__(robot_params, dt, rng, mc_checkpoints=(128,), budget_strategy="threshold",
                         geometry_screen=True, risk_budget_enabled=True, adaptive_exploration=True,
                         escape_enabled=True, **kwargs)


# Both spellings are used in project notes and are intentionally aliases.
BARA_MPPI = BARAMPPI
BaraMPPI = BARAMPPI


__all__ = ["BARALite", "BARAMPPI", "BARA_MPPI", "BaraMPPI", "STRATEGIES"]
