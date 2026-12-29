"""Exact binomial confidence intervals used by the adaptive risk evaluator.

The evaluator is allowed to look at a trajectory at three pre-declared sample
counts.  Bonferroni splitting of the error probability across those looks
keeps the coverage of the interval family at least the requested level for an
individual trajectory.  The interval is two-sided so that a safe decision
always uses its upper endpoint and a dangerous decision always uses its lower
endpoint.
"""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
from scipy.stats import beta


CHECKPOINTS = (128, 384, 1024)
DEFAULT_CONFIDENCE = 0.95


class RiskDecision(str, Enum):
    """Decision made from a confidence interval and a risk threshold."""

    SAFE = "safe"
    DANGEROUS = "dangerous"
    UNDETERMINED = "undetermined"


@dataclass(frozen=True, slots=True)
class BinomialInterval:
    """A Clopper--Pearson interval and the count that produced it."""

    successes: int
    trials: int
    lower: float
    upper: float
    confidence: float = DEFAULT_CONFIDENCE

    @property
    def estimate(self) -> float:
        return self.successes / self.trials

    def __iter__(self):
        # Convenient unpacking while retaining named fields for diagnostics.
        yield self.lower
        yield self.upper


def _validate_counts(successes: int, trials: int) -> tuple[int, int]:
    if isinstance(successes, bool) or not isinstance(successes, Integral):
        raise ValueError("successes must be an integer")
    if isinstance(trials, bool) or not isinstance(trials, Integral) or trials < 1:
        raise ValueError("trials must be a positive integer")
    successes, trials = int(successes), int(trials)
    if successes < 0 or successes > trials:
        raise ValueError("successes must be in [0, trials]")
    return successes, trials


def _validate_confidence(confidence: float) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        raise ValueError("confidence must be a finite number in (0, 1)")
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be a finite number in (0, 1)")
    return confidence


def clopper_pearson_interval(
    successes: int,
    trials: int,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    checkpoints: tuple[int, ...] = CHECKPOINTS,
) -> BinomialInterval:
    """Return a simultaneous Clopper--Pearson interval for one trajectory.

    ``checkpoints`` are the only planned looks at a trajectory.  The requested
    error probability is divided by their number, giving each two-sided
    interval level ``1 - (1-confidence)/len(checkpoints)``.  This is a direct
    union-bound guarantee and remains valid if a trajectory stops at any one
    of the declared checkpoints.  A single-look interval can be requested by
    passing ``checkpoints=(trials,)``.
    """
    successes, trials = _validate_counts(successes, trials)
    confidence = _validate_confidence(confidence)
    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    looks = tuple(int(n) for n in checkpoints)
    if any(n < 1 for n in looks) or len(set(looks)) != len(looks):
        raise ValueError("checkpoints must contain distinct positive integers")
    if trials not in looks:
        raise ValueError(f"trials must be one of the checkpoints {looks}")

    tail = (1.0 - confidence) / (2.0 * len(looks))
    lower = 0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - tail, successes + 1, trials - successes))
    return BinomialInterval(successes, trials, lower, upper, confidence)


@lru_cache(maxsize=16)
def interval_table(trials: int, confidence: float, looks: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the exact same two-sided limits for all possible hit counts."""
    _, n = _validate_counts(0, trials)
    _, looks = _validate_counts(0, looks)
    tail = (1 - _validate_confidence(confidence)) / (2 * looks)
    k = np.arange(1, n + 1)
    lower = np.r_[0.0, beta.ppf(tail, k, n - k + 1)]
    upper = np.r_[beta.ppf(1 - tail, k, n - k + 1), 1.0]
    lower.flags.writeable = upper.flags.writeable = False
    return lower, upper


def confidence_interval(*args, **kwargs) -> BinomialInterval:
    """Readable alias for :func:`clopper_pearson_interval`."""
    return clopper_pearson_interval(*args, **kwargs)


def classify_interval(
    lower: float | BinomialInterval,
    upper: float | None = None,
    threshold: float = 0.05,
) -> RiskDecision:
    """Classify a risk interval using conservative endpoint comparisons.

    A safe result requires ``upper <= threshold``.  A dangerous result
    requires ``lower > threshold``.  Equality at the lower endpoint remains
    unresolved, which avoids declaring danger without evidence above the
    threshold.
    """
    if isinstance(lower, BinomialInterval):
        if upper is not None:
            raise ValueError("upper must be omitted when passing an interval")
        lower, upper = lower.lower, lower.upper
    if upper is None:
        raise ValueError("upper is required")
    if any(not np.isfinite(float(v)) for v in (lower, upper)) or not 0 <= lower <= upper <= 1:
        raise ValueError("interval endpoints must satisfy 0 <= lower <= upper <= 1")
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise ValueError("threshold must be a finite number in [0, 1]")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number in [0, 1]")
    if upper <= threshold:
        return RiskDecision.SAFE
    if lower > threshold:
        return RiskDecision.DANGEROUS
    return RiskDecision.UNDETERMINED


def decision(lower: float | BinomialInterval, upper: float | None = None, threshold: float = 0.05) -> RiskDecision:
    """Alias for :func:`classify_interval`."""
    return classify_interval(lower, upper, threshold)


# Short aliases make the small statistical primitive convenient in notebooks
# and preserve the terminology used by the phase-one study.
clopper_pearson = clopper_pearson_interval
cp_interval = clopper_pearson_interval
classify = classify_interval


__all__ = [
    "CHECKPOINTS", "DEFAULT_CONFIDENCE", "RiskDecision", "BinomialInterval",
    "clopper_pearson_interval", "clopper_pearson", "cp_interval",
    "interval_table", "confidence_interval", "classify_interval", "classify", "decision",
]
