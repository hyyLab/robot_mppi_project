"""Paired, single-update MPPI risk experiment. Run from the repository root."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import betaincinv, ndtr

RESULTS = Path(__file__).resolve().parents[1] / "results"
SCENES = ("offset", "close", "grazing")
METHODS = ("uniform_1024", "threshold", "uniform_384", "boundary", "influence")
LOOKS = (128, 384, 1024)
K = 120
TAU = 0.05
ALPHA = 0.05
SCALE = np.array([1.0, 1.5])  # m/s, rad/s
RADIUS = 0.35  # sum of the two radii, m
DEFAULT_SEED = 20261228
BOOTSTRAPS = 5000


@dataclass(frozen=True)
class Candidates:
    actions: np.ndarray
    cost: np.ndarray
    dy: np.ndarray
    allowance: np.ndarray  # radius squared minus longitudinal separation squared
    sigma: float


@dataclass(frozen=True)
class Estimate:
    samples: np.ndarray
    hits: np.ndarray
    probability: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    action: np.ndarray
    mc_ms: float


def make_candidates(seed, scene):
    """Constant controls, one approaching obstacle, one uncertain offset per path."""
    rng = np.random.default_rng([seed, SCENES.index(scene), 0])
    if scene == "grazing":
        actions = rng.uniform([0.75, -0.1], [1.0, 0.1], size=(K, 2))
    else:
        actions = rng.uniform([0.3, -1.5], SCALE, size=(K, 2))
    v, w = actions.T[:, :, None]
    dt = 0.1
    t = dt * np.arange(1, 17)
    heading = w * (t - dt)
    x = np.cumsum(v * np.cos(heading) * dt, axis=1)
    y = np.cumsum(v * np.sin(heading) * dt, axis=1)
    cost = 3 * ((x[:, -1] - t[-1]) ** 2 + y[:, -1] ** 2) + 0.2 * (w[:, 0] / SCALE[1]) ** 2
    offset = rng.uniform(0.65, 0.95) if scene == "offset" else rng.uniform(0.15, 0.50)
    side = rng.choice([-1, 1])
    sigma = rng.uniform(0.14, 0.25)
    if scene == "grazing":
        # Put a straight pass near the 5% one-sided Gaussian tail. No oracle filtering.
        offset = RADIUS + 1.645 * sigma + rng.uniform(-0.02, 0.02)
    dy = y - side * offset
    dx = x - (1.8 - 0.85 * t)
    return Candidates(actions, cost, dy, RADIUS**2 - dx**2, sigma)


def exact_risk(batch):
    """Gaussian mass of the union of offset intervals, only for scoring."""
    truth = np.zeros(len(batch.cost))
    for i, (centres, allowance) in enumerate(zip(batch.dy, batch.allowance)):
        valid = allowance >= 0
        half = np.sqrt(allowance[valid])
        lo, hi = centres[valid] - half, centres[valid] + half
        right = -np.inf
        for a, b in sorted(zip(lo, hi)):
            if b > right:
                left = max(a, right)
                # Take differences in the nearer tail for numerical stability.
                if left > 0:
                    left, b_cdf = -b, -left
                else:
                    b_cdf = b
                truth[i] += ndtr(b_cdf / batch.sigma) - ndtr(left / batch.sigma)
                right = b
    return np.clip(truth, 0, 1)


def interval_tables():
    """Two-sided exact binomial intervals, 95% simultaneous over the three looks per arm."""
    tail = ALPHA / (2 * len(LOOKS))
    tables = {}
    for n in LOOKS:
        k = np.arange(1, n + 1)
        lower = np.r_[0.0, betaincinv(k, n - k + 1, tail)]
        tables[n] = np.column_stack((lower, 1 - lower[::-1]))
    return tables


def weights(cost, p):
    return np.exp(-cost - 6 * p - 4 * (p > TAU))


def impact(batch, p, lower, upper):
    """Change only one risk at a time, holding other candidates at point estimates."""
    current = weights(batch.cost, p)
    total = current.sum()
    numerator = current @ batch.actions

    def adjusted(endpoint):
        delta = weights(batch.cost, endpoint) - current
        return (numerator + delta[:, None] * batch.actions) / (total + delta[:, None])

    return np.linalg.norm((adjusted(lower) - adjusted(upper)) / SCALE, axis=1)


def sample_hits(batch, streams, indices, count):
    """Draw only requested path samples. Block temporaries for both small and large budgets."""
    hits = np.empty(len(indices), dtype=int)
    for start in range(0, len(indices), 16):
        ids = indices[start:start + 16]
        noise = np.empty((len(ids), count))
        for i, row in zip(ids, noise):
            streams[i].standard_normal(out=row)
        distance = batch.dy[ids, None, :] - (batch.sigma * noise)[:, :, None]
        np.square(distance, out=distance)
        events = (distance <= batch.allowance[ids, None, :]).any(axis=2)
        hits[start:start + len(ids)] = events.sum(axis=1)
    return hits


def estimate(batch, method, streams, tables):
    """No oracle argument. Both ranked methods have exactly 384*K draws."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    k = len(batch.cost)
    ids = np.arange(k)
    samples = np.zeros(k, dtype=int)
    hits = np.zeros(k, dtype=int)
    bounds = np.empty((k, 2))
    lower, upper = bounds.T
    mc_ns = 0
    looks = (int(method.split("_")[1]),) if method.startswith("uniform_") else LOOKS
    previous = 0
    for n in looks:
        start = perf_counter_ns()
        hits[ids] += sample_hits(batch, streams, ids, n - previous)
        mc_ns += perf_counter_ns() - start
        samples[ids] = n
        bounds[ids] = tables[n][hits[ids]]
        p = hits / samples
        if n == looks[-1]:
            break
        if method == "threshold":
            ids = ids[(lower[ids] <= TAU) & (upper[ids] > TAU)]
        else:
            if method == "influence":
                score = impact(batch, p, lower, upper)
            else:
                score = -np.abs(p - TAU)
            # All active arms have the same n. Ties keep candidate order.
            keep = k // 2 if n == LOOKS[0] else k // 5
            ids = ids[np.argsort(-score[ids], kind="stable")[:keep]]
        if not len(ids):
            break
        previous = n
    action = np.average(batch.actions, axis=0, weights=weights(batch.cost, p))
    return Estimate(samples, hits, p, lower, upper, action, mc_ns / 1e6)


def measure(batch, seed, scene, method, tables, repeats):
    """Match prefixes by candidate, independent of policy, scheduling or rank."""
    elapsed, mc = [], []
    for _ in range(repeats):
        streams = [np.random.default_rng([seed, SCENES.index(scene), 1, i])
                   for i in range(len(batch.cost))]
        start = perf_counter_ns()
        result = estimate(batch, method, streams, tables)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        mc.append(result.mc_ms)
    return result, np.array(elapsed), np.array(mc)


def metrics(batch, truth, result):
    ref = np.average(batch.actions, axis=0, weights=weights(batch.cost, truth))
    p = result.probability
    above = truth > TAU
    agree = (p > TAU) == above
    near = np.abs(truth - TAU) <= 0.02
    return dict(
        samples=int(result.samples.sum()),
        v=result.action[0], omega=result.action[1], ref_v=ref[0], ref_omega=ref[1],
        control_error=np.linalg.norm((result.action - ref) / SCALE),
        risk_mae=np.mean(np.abs(p - truth)), risk_bias=np.mean(p - truth),
        agreement=agree.mean(), above_count=int(above.sum()),
        false_safe_count=int((above & ~agree).sum()),
        near_count=int(near.sum()), near_correct=int(agree[near].sum()),
        coverage=np.mean((result.lower <= truth) & (truth <= result.upper)),
        mean_width=np.mean(result.upper - result.lower),
        unresolved=np.mean((result.lower <= TAU) & (TAU < result.upper)),
    )


def study(seed, trials, repeats):
    tables = interval_tables()
    summary, details = [], []
    for scene in SCENES:
        warmup = make_candidates(seed, scene)
        for method in METHODS:
            measure(warmup, seed, scene, method, tables, 1)
        for trial in range(trials):
            key = dict(seed=seed + trial, scene=scene)
            batch = make_candidates(**key)
            truth = exact_risk(batch)
            candidates = [
                dict(**key, candidate=i, v=v, omega=w, cost=batch.cost[i], true_p=truth[i])
                for i, (v, w) in enumerate(batch.actions)
            ]
            # Rotate timing order, keeping every method paired on the same problem.
            shift = trial % len(METHODS)
            for method in METHODS[shift:] + METHODS[:shift]:
                result, elapsed, mc = measure(batch, **key, method=method, tables=tables,
                                              repeats=repeats)
                row = dict(**key, method=method, **metrics(batch, truth, result),
                           update_ms=np.median(elapsed), mc_ms=np.median(mc))
                for j, (total, kernel) in enumerate(zip(elapsed, mc), 1):
                    row[f"update_ms_{j}"] = total
                    row[f"mc_ms_{j}"] = kernel
                summary.append(row)
                for item, n, hits in zip(candidates, result.samples, result.hits):
                    item[f"{method}_n"] = n
                    item[f"{method}_hits"] = hits
            details.extend(candidates)
    return summary, details


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_indices(trials):
    """Resample seed blocks. Keep all scenes and every method together."""
    return np.random.default_rng(789).integers(trials, size=(BOOTSTRAPS, trials))


def interval(values, indices):
    return np.percentile(values[indices].mean(axis=1), (2.5, 97.5))


def plot(summary, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13, 6.8), facecolor="#f7f9fa")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.156, right=0.97, top=0.80, bottom=0.14, hspace=0.55, wspace=0.19)
    ink, grey, teal = "#142e42", "#506978", "#007464"
    fig.text(0.042, 0.924, "How should one control update spend its risk samples?",
             size=20, weight="bold", color=ink)
    trials = len(summary) // (len(METHODS) * len(SCENES))
    fig.text(0.043, 0.874,
             f"{trials} seeds per scene   /   {len(SCENES)} scenes   /   {K} trajectories per update"
             "     •     Last three policies use the same sample budget", size=11, color=grey)
    panels = [
        ("samples", "Path samples  (thousands)", 0.001, 2),
        ("update_ms", "Risk + control update  (ms)", 1, 2),
        ("control_error", "First action error  (× 1,000)", 1000, 2),
        ("agreement", "Risk agreement  (%)", 100, 2),
        ("coverage", "Interval coverage  (%)", 100, 2),
        ("risk_mae", "Risk MAE  (percentage points)", 100, 2),
    ]
    labels = ["Uniform / 1,024", "Threshold stop", "Uniform / 384", "Near threshold", "Action impact"]
    indices = bootstrap_indices(trials)
    for ax, (field, title, scale, digits) in zip(axes.flat, panels):
        ax.set_facecolor("#f7f9fa")
        ax.set_title(title, loc="left", pad=11, size=11, color=ink, weight="bold")
        ax.set_ylim(4.6, -0.6)
        ax.set_yticks(range(5), labels if ax in axes[:, 0] else [""] * 5)
        ax.tick_params(length=0, pad=6, colors=grey, labelsize=10)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="#dce4e9", lw=0.7)
        ax.axhspan(1.5, 4.5, color="#e9f1f4", zorder=-1)
        for y, method in enumerate(METHODS):
            values = np.array([r[field] for r in summary if r["method"] == method]) * scale
            per_seed = values.reshape(len(SCENES), trials).mean(axis=0)
            lo, hi = interval(per_seed, indices)
            mean = per_seed.mean()
            color = teal if method == "influence" else ink
            ax.plot([lo, hi], [y, y], lw=2, color=color, solid_capstyle="round")
            ax.plot(mean, y, "o", ms=7, color=color, mec="white", mew=0.7)
            ax.annotate(f"{mean:.{digits}f}", (hi, y), xytext=(6, 0),
                        textcoords="offset points", va="center", size=10, color=color)
        left, right = ax.dataLim.intervalx
        span = max(right - left, 0.01)
        ax.set_xlim(left - 0.06 * span, right + 0.4 * span)
    fig.text(0.043, 0.041,
             "Dots show means. Lines show 95% bootstrap intervals over paired seeds."
             "   Coverage counts true probabilities inside the reported risk intervals.",
             size=10, color=grey)
    fig.savefig(path, dpi=165)


def summarize(path):
    """Reproduce the report from saved rows, including timings from that run."""
    import pandas as pd

    frame = pd.read_csv(path)
    frame["within_5ms"] = frame.update_ms <= 5
    fields = ["samples", "mc_ms", "update_ms", "within_5ms", "control_error",
              "agreement", "coverage", "risk_mae", "risk_bias", "mean_width", "unresolved"]
    for label, data in [("all", frame), *frame.groupby("scene")]:
        print(f"\n{label} ({data.seed.nunique()} seeds)")
        groups = data.groupby("method")
        report = groups[fields].mean()
        report["p95_ms"] = groups.update_ms.quantile(0.95)
        report["near_agree"] = groups.near_correct.sum() / groups.near_count.sum()
        report["false_safe"] = groups.false_safe_count.sum() / groups.above_count.sum()
        print(report.loc[list(METHODS)].to_string(float_format="{:.7f}".format))

    print("\nPaired differences, influence minus comparator (mean and 95% bootstrap CI)")
    indices = bootstrap_indices(frame.seed.nunique())
    for metric in ("update_ms", "control_error", "agreement", "coverage", "risk_mae"):
        means = frame.groupby(["seed", "method"])[metric].mean().unstack()
        for method in METHODS[:-1]:
            diff = (means.influence - means[method]).to_numpy()
            lo, hi = interval(diff, indices)
            print(f"{metric:14} {method:13} {diff.mean():+.7f} [{lo:+.7f}, {hi:+.7f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--trials", type=int, default=50, help="seeds per scene")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats per update")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--summary-only", action="store_true",
                        help="read the saved study CSV without running or overwriting it")
    args = parser.parse_args()
    if args.summary_only:
        summarize(args.out / "phase1_mc_study.csv")
        return
    if args.seed < 0 or min(args.trials, args.repeats) < 1:
        parser.error("seed must be nonnegative and trials and repeats must be positive")
    rows, candidates = study(args.seed, args.trials, args.repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "phase1_mc_study.csv", rows)
    write_csv(args.out / "phase1_mc_candidates.csv", candidates)
    plot(rows, args.out / "phase1_mc_study.png")
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        fields = ("samples", "mc_ms", "update_ms", "control_error", "agreement", "coverage")
        print(method, " ".join(f"{f}={np.mean([r[f] for r in group]):.6g}" for f in fields))


if __name__ == "__main__":
    main()
