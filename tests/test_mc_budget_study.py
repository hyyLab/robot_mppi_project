import csv
import sys

import numpy as np
import pytest
from scipy.stats import binomtest, norm

from scripts import mc_budget_study as mc


@pytest.fixture(scope="module")
def tables():
    return mc.interval_tables()


def test_exact_risk_integrates_interval_union():
    # [-1,1] U [0,2], disjoint tails, and a path missing the obstacle in x.
    batch = mc.Candidates(
        actions=np.zeros((3, 2)), cost=np.zeros(3),
        dy=np.array([[0, 1], [-2, 2], [0, 0]]),
        allowance=np.array([[1, 1], [1, 1], [-1, -1]]), sigma=1.0,
    )
    expected = [norm.cdf(2) - norm.cdf(-1), 2 * (norm.cdf(-1) - norm.cdf(-3)), 0.0]
    np.testing.assert_allclose(mc.exact_risk(batch), expected)


def test_collision_is_any_step_with_one_shared_offset():
    batch = mc.Candidates(
        actions=np.zeros((1, 2)), cost=np.zeros(1),
        dy=np.array([[0.0, 1.0]]), allowance=np.array([[0.25, 0.25]]), sigma=1.0,
    )

    class Draws:
        def standard_normal(self, out):
            out[:] = [-0.51, -0.5, 0.5, 1.0, 1.51]

    # Shared endpoint 0.5 collides twice, but counts as one path.
    assert mc.sample_hits(batch, [Draws()], np.array([0]), 5).item() == 3


@pytest.mark.parametrize("n", mc.LOOKS)
def test_intervals_match_exact_binomial_with_look_correction(n, tables):
    for hits in [0, 1, n // 2, n - 1, n]:
        expected = binomtest(hits, n).proportion_ci(
            confidence_level=1 - mc.ALPHA / len(mc.LOOKS), method="exact"
        )
        np.testing.assert_allclose(tables[n][hits], expected, atol=1e-10)
    assert np.all(np.diff(tables[n], axis=0) >= 0)


def test_impact_matches_recomputing_each_normalized_action():
    batch = mc.make_candidates(12, "close")
    p = np.linspace(0.0, 0.2, mc.K)
    lo, hi = np.clip(p - 0.04, 0, 1), p + 0.04
    expected = []
    for i in range(mc.K):
        actions = []
        for endpoint in (lo, hi):
            changed = p.copy()
            changed[i] = endpoint[i]
            weights = np.exp(-batch.cost - 6 * changed - 4 * (changed > 0.05))
            actions.append(np.average(batch.actions, axis=0, weights=weights))
        expected.append(np.linalg.norm((actions[1] - actions[0]) / [1, 1.5]))
    np.testing.assert_allclose(mc.impact(batch, p, lo, hi), expected, atol=1e-13)


def test_identical_actions_have_zero_impact():
    batch = mc.make_candidates(13, "offset")
    batch.actions[:] = [0.9, 0.1]
    p = np.full(mc.K, 0.05)
    np.testing.assert_allclose(mc.impact(batch, p, p - 0.01, p + 0.01), 0, atol=1e-14)


def test_priority_changes_when_action_changes(monkeypatch, tables):
    batch = mc.make_candidates(31, "close")
    batch.cost[:] = 0
    batch.actions[:] = [0.6, 0]
    batch.actions[-1] = [0.6, 1.0]
    monkeypatch.setattr(mc, "sample_hits",
                        lambda _batch, _streams, ids, n: np.full(len(ids), round(n * 0.05)))
    ranked = mc.estimate(batch, "influence", None, tables)
    boundary = mc.estimate(batch, "boundary", None, tables)
    assert ranked.samples[-1] == 1024
    assert boundary.samples[-1] == 128


def test_threshold_stops_both_sides_and_continues_ambiguous(monkeypatch, tables):
    batch = mc.make_candidates(32, "offset")
    calls = []

    def hits(_batch, _streams, ids, n):
        calls.append((len(ids), n))
        return np.where(ids == 0, n, np.where(ids == 1, round(n * 0.05), 0))

    monkeypatch.setattr(mc, "sample_hits", hits)
    result = mc.estimate(batch, "threshold", None, tables)
    assert calls == [(mc.K, 128), (1, 256), (1, 640)]
    assert result.samples[1] == 1024
    assert result.samples.sum() == 128 * (mc.K - 1) + 1024
    assert result.lower[0] > mc.TAU >= result.upper[2]
    assert result.lower[1] <= mc.TAU < result.upper[1]


@pytest.mark.parametrize("method", mc.METHODS)
def test_actual_budget_and_matched_prefixes(method, tables):
    seed, scene = 14, "grazing"
    batch = mc.make_candidates(seed, scene)
    r, total, kernel = mc.measure(batch, seed, scene, method, tables, 1)
    if method in ("boundary", "influence", "uniform_384"):
        assert r.samples.sum() == 384 * mc.K
    if method in ("boundary", "influence"):
        assert [np.sum(r.samples == n) for n in mc.LOOKS] == [60, 36, 24]
    if method.startswith("uniform_"):
        assert np.all(r.samples == int(method.split("_")[1]))
    assert np.isin(r.samples, mc.LOOKS).all()
    assert total[0] >= kernel[0] >= 0
    for i, n in enumerate(r.samples):
        rng = np.random.default_rng([seed, mc.SCENES.index(scene), 1, i])
        z = rng.normal(0, batch.sigma, 1024)[:n]
        events = (batch.dy[i] - z[:, None]) ** 2 <= batch.allowance[i]
        assert r.hits[i] == events.any(axis=1).sum()
        np.testing.assert_allclose([r.lower[i], r.upper[i]], tables[n][r.hits[i]])


def test_scoring_uses_truth_including_threshold_equality():
    batch = mc.Candidates(
        np.array([[1, 0], [0, 1.5]]), np.zeros(2), np.zeros((2, 1)), np.zeros((2, 1)), 1
    )
    truth = np.array([0.05, 0.06])
    r = mc.Estimate(np.array([100, 100]), np.array([6, 4]), np.array([0.06, 0.04]),
                    np.array([0.05, 0]), np.array([0.08, 0.05]), np.array([0, 1.5]), 0)
    m = mc.metrics(batch, truth, r)
    assert m["coverage"] == 0.5
    assert m["agreement"] == 0
    assert m["near_count"] == 2 and m["near_correct"] == 0
    assert m["false_safe_count"] == m["above_count"] == 1
    assert m["control_error"] == pytest.approx(np.sqrt(2) / (1 + np.exp(-4.06)))


def test_cli_reproducible_results_and_plot(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["study", "--seed", "9", "--trials", "1",
                                     "--repeats", "1", "--out", str(tmp_path)])

    def run():
        mc.main()
        with (tmp_path / "phase1_mc_study.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with (tmp_path / "phase1_mc_candidates.csv").open(encoding="utf-8") as f:
            candidates = list(csv.DictReader(f))
        assert len(rows) == len(mc.METHODS) * len(mc.SCENES)
        assert len(candidates) == mc.K * len(mc.SCENES)
        for row in rows:
            draws = sum(int(c[row["method"] + "_n"]) for c in candidates
                        if c["scene"] == row["scene"])
            assert draws == int(row["samples"])
        assert (tmp_path / "phase1_mc_study.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        return candidates, [{k: v for k, v in r.items() if "_ms" not in k} for r in rows]

    assert run() == run()
    path = tmp_path / "phase1_mc_study.csv"
    saved = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["study", "--summary-only", "--out", str(tmp_path)])
    mc.main()
    assert "Paired differences" in capsys.readouterr().out
    assert path.read_bytes() == saved


@pytest.mark.parametrize("parameter", ["--seed", "--trials", "--repeats"])
def test_invalid_arguments(parameter, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["study", parameter, "-1"])
    with pytest.raises(SystemExit) as exc:
        mc.main()
    assert exc.value.code == 2
