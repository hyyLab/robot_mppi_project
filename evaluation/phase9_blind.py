"""Phase 9.6. Score the single preregistered batch separately from all historical data."""

import numpy as np
import pandas as pd

from .phase9_ablation import comparisons as paired_comparisons
from .phase9_formal import ALGORITHMS, PAIRS


def comparisons(episodes, seeds):
    """Require the exact cohort, even for otherwise balanced subsets or shifts."""
    if (len(seeds) != 30 or len(set(seeds)) != 30 or set(episodes.seed) != set(seeds)
            or set(episodes.batch) != {"blind"} or set(episodes.scenario) != set("ABCDEF")
            or set(episodes.algorithm) != set(ALGORITHMS)):
        raise ValueError("incomplete or unexpected blind design")
    # Shared analysis checks the complete product and exclusive outcomes in both
    # modes, and adjusts only the pooled tests. Do not publish exploratory rows.
    tests = paired_comparisons(episodes, PAIRS)
    pooled = tests.loc[tests.scenario == "all"].reset_index(drop=True)
    pooled.insert(0, "batch", "blind")
    return pooled


def acceptance(summary, limits):
    """Report all required checks, the separate zero target and continuous audit."""
    guide = summary.loc[summary.algorithm == "Lite-Guide"].set_index(["mode", "scenario"])
    sizes = {"all": 180, "CDF": 90, **dict.fromkeys("ABCDEF", 30)}
    expected = pd.MultiIndex.from_product([("native", "deadline"), list(sizes)])
    if (not guide.index.is_unique or set(guide.index) != set(expected)
            or set(guide.batch) != {"blind"}
            or any(guide.at[key, "n"] != sizes[key[1]] for key in expected)):
        raise ValueError("incomplete blind acceptance denominators")

    rows = []

    def check(mode, metric, limit, scope="all", target="required"):
        value = guide.at[(mode, scope), metric]
        if not np.isfinite(value):
            raise ValueError(f"missing {metric} in {mode} {scope}")
        minimum = metric == "reached"
        rows.append(dict(batch="blind", mode=mode, scenario=scope, metric=metric,
                         target=target, value=value, operator=">=" if minimum else "<=",
                         limit=limit, passed=bool(value >= limit if minimum else value <= limit)))

    native = limits["native"]
    for scope in ("all", "B", "E", "CDF"):
        check("native", "reached", native["min_reached"][scope], scope)
    for metric in ("collision", "continuous_only", "episode_mean_ms"):
        check("native", metric, native["max_" + metric])
    check("native", "episode_p95_mean_ms", native["max_F_episode_p95_mean_ms"], "F")

    deadline = limits["deadline"]
    check("deadline", "miss_rate", deadline["max_miss_rate"])
    for scene in "ABCDEF":
        check("deadline", "miss_rate", deadline["max_scene_miss_rate"], scene)
    check("deadline", "net_loss", deadline["max_net_loss"])
    check("deadline", "collision", deadline["max_collision"])
    check("deadline", "collision", deadline["collision_target"], target="zero")
    check("deadline", "continuous_only", deadline["continuous_only_audit"], target="audit")
    return pd.DataFrame(rows)
