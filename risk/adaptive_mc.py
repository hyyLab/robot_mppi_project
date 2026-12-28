"""Three-layer adaptive Monte Carlo risk evaluation.

The class in this module deliberately has no dependency on a planner.  A
planner supplies predicted paths and receives one estimate per path.  The
optional sampler callback makes the evaluator useful for deterministic unit
tests and for alternative prediction models.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter_ns
from typing import Callable, Iterable

import numpy as np

from environment.obstacles import ObstacleState

from .confidence import (
    CHECKPOINTS,
    DEFAULT_CONFIDENCE,
    BinomialInterval,
    RiskDecision,
    classify_interval,
    clopper_pearson_interval,
)


EventSampler = Callable[[np.ndarray, int], np.ndarray]
PriorityFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class AdaptiveUpdate:
    """One batch allocation made by the evaluator."""

    checkpoint: int
    active_count: int
    samples_added: int
    risk_evaluations: int
    elapsed_ms: float

    @property
    def risk_calculations(self) -> int:
        return self.risk_evaluations


@dataclass(frozen=True, slots=True)
class TrajectoryRiskEstimate:
    """Risk estimate and audit information for one candidate trajectory."""

    samples: int
    hits: int
    probability: float
    lower: float
    upper: float
    decision: RiskDecision
    elapsed_ms: float
    risk_evaluations: int
    geometric: bool = False

    @property
    def interval(self) -> tuple[float, float]:
        return self.lower, self.upper

    @property
    def unresolved(self) -> bool:
        return self.decision is RiskDecision.UNDETERMINED

    @property
    def sample_count(self) -> int:
        return self.samples

    @property
    def risk_calculations(self) -> int:
        return self.risk_evaluations


@dataclass(frozen=True, slots=True)
class AdaptiveMCResult:
    """Batch result with both per-trajectory and per-update accounting."""

    estimates: tuple[TrajectoryRiskEstimate, ...]
    updates: tuple[AdaptiveUpdate, ...]
    elapsed_ms: float
    strategy: str

    @property
    def samples(self) -> np.ndarray:
        return np.asarray([e.samples for e in self.estimates], dtype=int)

    @property
    def hits(self) -> np.ndarray:
        return np.asarray([e.hits for e in self.estimates], dtype=int)

    @property
    def probability(self) -> np.ndarray:
        return np.asarray([e.probability for e in self.estimates], dtype=float)

    @property
    def lower(self) -> np.ndarray:
        return np.asarray([e.lower for e in self.estimates], dtype=float)

    @property
    def upper(self) -> np.ndarray:
        return np.asarray([e.upper for e in self.estimates], dtype=float)

    @property
    def decisions(self) -> tuple[RiskDecision, ...]:
        return tuple(e.decision for e in self.estimates)

    @property
    def total_risk_evaluations(self) -> int:
        return int(sum(e.risk_evaluations for e in self.estimates))

    @property
    def risk_calculations(self) -> int:
        return self.total_risk_evaluations

    @property
    def unresolved_fraction(self) -> float:
        return float(np.mean([e.unresolved for e in self.estimates])) if self.estimates else 0.0

    @property
    def confidence_coverage_ready(self) -> bool:
        """Whether every MC-estimated arm stopped at a declared checkpoint."""
        return all(e.samples == 0 or e.samples in CHECKPOINTS for e in self.estimates)


def _validate_strategy(strategy: str) -> str:
    aliases = {"early_stop": "threshold", "threshold_near": "boundary", "influence_first_control": "influence"}
    strategy = aliases.get(strategy, strategy)
    if strategy not in {"uniform", "threshold", "boundary", "influence"}:
        raise ValueError("strategy must be uniform, threshold, boundary, or influence")
    return strategy


def _nominal_gaps(
    xy: np.ndarray, obstacles: tuple[ObstacleState, ...], dt: float, radius: float
) -> np.ndarray:
    """Signed gaps against the mean constant-velocity forecast."""
    n, horizon, _ = xy.shape
    times = dt * np.arange(1, horizon + 1)
    gaps = np.full((n, horizon), np.inf, dtype=float)
    for obj in obstacles:
        centre_x = obj.x + obj.vx * times
        centre_y = obj.y + obj.vy * times
        gap = np.hypot(xy[:, :, 0] - centre_x, xy[:, :, 1] - centre_y)
        gap -= radius + obj.radius
        np.minimum(gaps, gap, out=gaps)
    return gaps


def geometric_bounds(
    xy: np.ndarray,
    obstacles: tuple[ObstacleState, ...],
    dt: float,
    radius: float,
    velocity_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Conservative lower/upper risk bounds for the zero-MC geometry layer.

    For a moving obstacle, its velocity error is isotropic Gaussian.  At time
    ``t`` the position error has a Rayleigh tail, so ``exp(-d^2/(2 t^2 s^2))``
    bounds the probability of reaching a circle whose nominal gap is ``d``.
    A union bound over time and obstacles yields the upper bound.  For a
    nominal penetration, the probability of an error ball that keeps the
    obstacle inside the circle gives a lower bound.  Stationary obstacles and
    zero sigma reduce to deterministic bounds.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError("xy must have shape (N, horizon, 2)")
    if not np.isfinite(xy).all() or not np.isfinite(dt) or dt <= 0 or not np.isfinite(radius) or radius < 0:
        raise ValueError("xy, dt, and radius must be finite with positive dt")
    if not np.isfinite(velocity_sigma) or velocity_sigma < 0:
        raise ValueError("velocity_sigma must be finite and nonnegative")
    lower = np.zeros(len(xy), dtype=float)
    upper = np.zeros(len(xy), dtype=float)
    if not obstacles:
        return lower, upper
    gaps = _nominal_gaps(xy, obstacles, dt, radius)
    times = dt * np.arange(1, xy.shape[1] + 1, dtype=float)
    sigma = float(velocity_sigma)
    for i in range(len(xy)):
        lower_i = 0.0
        upper_i = 0.0
        for obj in obstacles:
            obj_gaps = np.hypot(
                xy[i, :, 0] - (obj.x + obj.vx * times),
                xy[i, :, 1] - (obj.y + obj.vy * times),
            ) - (radius + obj.radius)
            if obj.vx == 0 and obj.vy == 0 or sigma == 0:
                if np.any(obj_gaps < 0):
                    lower_i = 1.0
                continue
            for gap, t in zip(obj_gaps, times):
                if gap < 0:
                    margin = -float(gap)
                    lower_i = max(lower_i, 1.0 - np.exp(-0.5 * (margin / (t * sigma)) ** 2))
                    # A nominal penetration has no useful finite tail upper
                    # bound.  Keep the interval conservative and let the
                    # confidence layer decide from MC samples if needed.
                    upper_i = 1.0
                else:
                    upper_i += np.exp(-0.5 * (float(gap) / (t * sigma)) ** 2)
        lower[i] = min(1.0, lower_i)
        upper[i] = min(1.0, max(lower[i], upper_i))
    return lower, upper


def _builtin_sampler(
    xy: np.ndarray,
    obstacles: tuple[ObstacleState, ...],
    dt: float,
    radius: float,
    velocity_sigma: float,
    rng: np.random.Generator,
) -> EventSampler:
    """Build a per-candidate world sampler with one error per obstacle/world."""
    times = dt * np.arange(1, xy.shape[1] + 1, dtype=float)
    # Candidate-local streams make every strategy consume the same prefix for
    # a given candidate.  A later batch or a different active-arm ordering
    # therefore cannot change the random worlds used by another strategy.
    seeds = rng.integers(0, 2**63, size=len(xy), dtype=np.int64)
    streams = [np.random.default_rng(int(seed)) for seed in seeds]

    def sample(indices: np.ndarray, count: int) -> np.ndarray:
        result = np.zeros((len(indices), count), dtype=bool)
        # Process a small candidate block at once.  This keeps the temporary
        # distance tensor bounded while avoiding a Python loop over every
        # candidate and every Monte Carlo world.
        for start in range(0, len(indices), 64):
            block_ids = indices[start:start + 64]
            paths = xy[block_ids]
            hit = np.zeros((len(block_ids), count), dtype=bool)
            for obj in obstacles:
                if obj.vx == 0 and obj.vy == 0 or velocity_sigma == 0:
                    centres = np.column_stack((obj.x + obj.vx * times, obj.y + obj.vy * times))
                    hit_value = np.sum((paths - centres[None, :, :]) ** 2, axis=2) < (radius + obj.radius) ** 2
                    hit |= hit_value.any(axis=1)[:, None]
                    continue
                errors = np.stack([
                    streams[int(candidate)].normal(0.0, velocity_sigma, size=(count, 2))
                    for candidate in block_ids
                ], axis=0)
                centres = np.empty((len(block_ids), count, len(times), 2), dtype=float)
                centres[:, :, :, 0] = obj.x + times[None, None, :] * (obj.vx + errors[:, :, 0, None])
                centres[:, :, :, 1] = obj.y + times[None, None, :] * (obj.vy + errors[:, :, 1, None])
                distance = np.sum((paths[:, None, :, :] - centres) ** 2, axis=3)
                hit |= (distance < (radius + obj.radius) ** 2).any(axis=2)
            result[start:start + len(block_ids)] = hit
        return result

    return sample


class AdaptiveMCEvaluator:
    """Risk estimator with geometry, sequential confidence, and budget layers."""

    def __init__(
        self,
        *,
        threshold: float = 0.05,
        confidence: float = DEFAULT_CONFIDENCE,
        checkpoints: Iterable[int] = CHECKPOINTS,
        max_samples: int | None = None,
        velocity_sigma: float = 0.12,
        rng: np.random.Generator | None = None,
    ):
        if not isinstance(threshold, Real) or isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be a finite number in [0, 1]")
        if not isinstance(velocity_sigma, Real) or isinstance(velocity_sigma, bool) or not np.isfinite(velocity_sigma) or velocity_sigma < 0:
            raise ValueError("velocity_sigma must be finite and nonnegative")
        raw_points = tuple(checkpoints)
        if (not raw_points or any(isinstance(n, bool) or not isinstance(n, Integral) for n in raw_points)):
            raise ValueError("checkpoints must be integers")
        points = tuple(int(n) for n in raw_points)
        if not points or any(n < 1 for n in points) or tuple(sorted(set(points))) != points:
            raise ValueError("checkpoints must be distinct positive integers in ascending order")
        if max_samples is not None:
            if isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples < points[0]:
                raise ValueError("max_samples must be an integer >= the first checkpoint")
            max_samples = int(max_samples)
            points = tuple(n for n in points if n <= max_samples)
            if points[-1] != max_samples:
                points = (*points, max_samples)
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        # Validate confidence through the interval implementation without
        # consuming a sample stream.
        clopper_pearson_interval(0, points[0], float(confidence), checkpoints=points)
        self.threshold = float(threshold)
        self.confidence = float(confidence)
        self.checkpoints = points
        self.velocity_sigma = float(velocity_sigma)
        self.rng = rng if rng is not None else np.random.default_rng()

    def evaluate(
        self,
        xy: np.ndarray,
        obstacles: tuple[ObstacleState, ...] = (),
        *,
        dt: float = 0.05,
        radius: float = 0.25,
        sampler: EventSampler | None = None,
        sample_fn: EventSampler | None = None,
        strategy: str = "threshold",
        priorities: np.ndarray | None = None,
        priority_fn: PriorityFunction | None = None,
        geometry: bool = True,
    ) -> AdaptiveMCResult:
        """Evaluate all paths and return auditable estimates.

        ``sampler(indices, count)`` must return a boolean matrix with one row
        per requested trajectory and one column per newly drawn MC world.  If
        omitted, the sampler uses the obstacle velocity-uncertainty model from
        :func:`risk.risk_mppi.collision_probability`.
        """
        strategy = _validate_strategy(strategy)
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 3 or xy.shape[-1] != 2 or not np.isfinite(xy).all():
            raise ValueError("xy must have shape (N, horizon, 2) and finite values")
        obstacles = tuple(obstacles)
        n = len(xy)
        if n == 0:
            return AdaptiveMCResult((), (), 0.0, strategy)
        if priorities is not None:
            priorities = np.asarray(priorities, dtype=float)
            if priorities.shape != (n,) or not np.isfinite(priorities).all():
                raise ValueError("priorities must be a finite vector with one value per path")

        if sampler is not None and sample_fn is not None:
            raise ValueError("pass sampler or sample_fn, not both")
        if sampler is None:
            sampler = sample_fn
        if sampler is None:
            sampler = _builtin_sampler(xy, obstacles, dt, radius, self.velocity_sigma, self.rng)

        start_all = perf_counter_ns()
        samples = np.zeros(n, dtype=int)
        hits = np.zeros(n, dtype=int)
        lower = np.zeros(n, dtype=float)
        upper = np.ones(n, dtype=float)
        probability = np.zeros(n, dtype=float)
        # ``np.full`` coerces a str-backed Enum to a plain string even with an
        # object dtype on some NumPy versions.  Preserve Enum identity because
        # callers use the three-state values for exact comparisons.
        decisions = np.empty(n, dtype=object)
        decisions[:] = [RiskDecision.UNDETERMINED] * n
        elapsed = np.zeros(n, dtype=float)
        risk_evaluations = np.zeros(n, dtype=int)
        geometric_flags = np.zeros(n, dtype=bool)
        active = np.arange(n, dtype=int)
        updates: list[AdaptiveUpdate] = []

        if geometry:
            geo_lower, geo_upper = geometric_bounds(xy, obstacles, dt, radius, self.velocity_sigma)
            for i in range(n):
                geo_decision = classify_interval(geo_lower[i], geo_upper[i], self.threshold)
                if geo_decision is not RiskDecision.UNDETERMINED:
                    lower[i], upper[i] = geo_lower[i], geo_upper[i]
                    probability[i] = geo_lower[i] if geo_decision is RiskDecision.DANGEROUS else 0.0
                    decisions[i] = geo_decision
                    geometric_flags[i] = True
            active = np.asarray(
                [i for i, value in enumerate(decisions) if value is RiskDecision.UNDETERMINED],
                dtype=int,
            )

        previous = 0
        for checkpoint in self.checkpoints:
            if not len(active):
                break
            if strategy == "uniform":
                requested = active.copy()
            else:
                requested = active.copy()
            added = checkpoint - previous
            if added <= 0:
                continue
            tic = perf_counter_ns()
            events = np.asarray(sampler(requested, added), dtype=bool)
            if events.shape != (len(requested), added):
                raise ValueError("sampler must return shape (len(indices), count)")
            hits[requested] += events.sum(axis=1)
            samples[requested] = checkpoint
            for i in requested:
                probability[i] = hits[i] / samples[i]
                interval = clopper_pearson_interval(
                    int(hits[i]), int(samples[i]), self.confidence, checkpoints=self.checkpoints
                )
                lower[i], upper[i] = interval.lower, interval.upper
                decisions[i] = classify_interval(interval, threshold=self.threshold)
            elapsed_ms = (perf_counter_ns() - tic) / 1e6
            elapsed[requested] += elapsed_ms
            evaluations = len(requested) * added
            risk_evaluations[requested] += added
            updates.append(AdaptiveUpdate(checkpoint, len(requested), added, evaluations, elapsed_ms))

            if checkpoint == self.checkpoints[-1]:
                break
            unresolved = requested[
                np.asarray([decisions[i] is RiskDecision.UNDETERMINED for i in requested], dtype=bool)
            ]
            if strategy == "uniform":
                active = requested
            elif strategy == "threshold":
                active = unresolved
            else:
                if not len(unresolved):
                    active = unresolved
                else:
                    if strategy == "influence" and priority_fn is not None:
                        score_all = np.asarray(priority_fn(probability, lower, upper), dtype=float)
                        if score_all.shape != (n,) or not np.isfinite(score_all).all():
                            raise ValueError("priority_fn must return one finite score per path")
                        score = score_all[unresolved]
                        order = np.argsort(-score, kind="stable")
                    elif strategy == "influence" and priorities is not None:
                        score = priorities[unresolved]
                        order = np.argsort(-score, kind="stable")
                    else:
                        score = -np.abs(probability[unresolved] - self.threshold)
                        order = np.argsort(-score, kind="stable")
                    fraction = 0.5 if checkpoint == self.checkpoints[0] else 0.2
                    keep = max(1, int(np.ceil(fraction * len(unresolved))))
                    active = unresolved[order[:keep]]
            previous = checkpoint

        total_ms = (perf_counter_ns() - start_all) / 1e6
        estimates = tuple(
            TrajectoryRiskEstimate(
                int(samples[i]), int(hits[i]), float(probability[i]), float(lower[i]), float(upper[i]),
                decisions[i], float(elapsed[i]), int(risk_evaluations[i]), bool(geometric_flags[i])
            ) for i in range(n)
        )
        return AdaptiveMCResult(estimates, tuple(updates), total_ms, strategy)


def evaluate_adaptive_mc(*args, **kwargs) -> AdaptiveMCResult:
    """Convenience wrapper around :class:`AdaptiveMCEvaluator`."""
    evaluator = kwargs.pop("evaluator", None)
    if evaluator is None:
        evaluator = AdaptiveMCEvaluator()
    return evaluator.evaluate(*args, **kwargs)


__all__ = [
    "AdaptiveUpdate", "TrajectoryRiskEstimate", "AdaptiveMCResult", "AdaptiveMCEvaluator",
    "geometric_bounds", "evaluate_adaptive_mc", "EventSampler", "PriorityFunction",
]
