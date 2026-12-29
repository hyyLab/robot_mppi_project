"""Check the registration, batch boundary, recovery and replay without a timed experiment."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments import benchmark
from scripts import phase9_ablation as blocks
from scripts import phase9_formal as formal
from scripts.phase9_formal_summary import acceptance


def test_formal_freeze_and_all_keys(monkeypatch):
    spec = formal.design()
    guide = spec["variants"]["Lite-Guide"]
    assert guide == dict(spec["variants"]["BARA-Lite"], narrow_guidance=True)
    assert guide["adaptive_exploration"] and guide["escape_enabled"] and not guide["narrow_barrier"]
    assert guide["mc_checkpoints"] == [128] and guide["shared_worlds"]
    assert spec["variants"]["BARA-full"]["mc_checkpoints"] == [128, 384]
    assert spec["variants"]["DRPA-Risk64"]["mc_samples"] == 64
    assert spec["config"]["mppi"]["num_samples"] == 32
    assert spec["config"]["mppi"]["horizon"] == 20
    assert spec["modes"] == {"native": None, "deadline": 8.0}
    for batch, start in (("first", 0), ("second", 1000)):
        for i, scene in enumerate("ABCDEF"):
            rows = list(formal.schedule(batch, scene))
            expected = list(product([scene], range(start, start+30), formal.ALGORITHMS, formal.MODES))
            assert len(rows) == len(set(key for key, _ in rows)) == 420
            assert set(key for key, _ in rows) == set(expected)
            order = np.random.default_rng([95, i, start]).permutation(14)
            assert rows[:14] == [(expected[j], pos) for pos, j in enumerate(order, 1)]
    monkeypatch.setattr(formal, "load_config", lambda: {})
    with pytest.raises(ValueError, match="frozen"):
        formal.design()


def test_no_skipping_blocks_or_mixing_runs(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        formal.run(tmp_path, "second", ("A",))
    with pytest.raises(ValueError, match="incomplete"):
        formal.run(tmp_path, "first", ("B",))
    assert not list(tmp_path.rglob("*.gz"))
    path = tmp_path / "config.yaml"
    snapshot = yaml.safe_load(path.read_text(encoding="utf-8"))
    snapshot["effective"]["narrow_barrier"] = True
    path.write_text(yaml.safe_dump(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        formal.run(tmp_path, "first", ("A",))
    path.unlink()
    (tmp_path / "foreign").touch()
    with pytest.raises(ValueError, match="empty"):
        formal.run(tmp_path, "first", ("A",))


def test_formal_resume_deadline_and_audit(tmp_path, monkeypatch):
    settings = formal.design()
    settings["config"]["simulation"]["max_steps"] = 2
    monkeypatch.setattr(formal, "design", lambda: settings)
    monkeypatch.setattr(formal, "SCENARIO_NAMES", ("A",))
    monkeypatch.setitem(formal.BATCHES, "first", (0,))
    monkeypatch.setitem(formal.BATCHES, "second", (1000,))
    # Exercise the actual scheduler, simulator, append/recovery and summary.
    # The real statistical module requires all 180 pairs, covered separately.
    monkeypatch.setattr(formal, "comparisons", lambda frame: frame[["batch", "algorithm"]])
    ticks = iter([0, 8_000_000, 10_000_000, 18_000_001] * 28)
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
    original = blocks.run_episode

    def interrupted(*args, **kwargs):
        if (tmp_path / "first" / "episodes_A.csv").exists():
            raise InterruptedError
        return original(*args, **kwargs)

    monkeypatch.setattr(blocks, "run_episode", interrupted)
    with pytest.raises(InterruptedError):
        formal.run(tmp_path, "first", ("A",))
    path = tmp_path / "first" / "actions_A.csv.gz"
    prefix = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b"partial")
    monkeypatch.setattr(blocks, "run_episode", original)
    for batch in ("first", "second"):
        formal.run(tmp_path, batch, ("A",))
        formal.run(tmp_path, batch, ("A",))
        data = formal.analyze(tmp_path, batch)
        formal.analyze(tmp_path, batch)
        assert len(data) == 14 and data.timeout.sum() == 14
        assert data.loc[data["mode"] == "deadline", "deadline_misses"].eq(1).all()
        assert len(pd.read_csv(tmp_path / batch / "failures.csv")) == 14
    assert path.read_bytes().startswith(prefix)
    path.write_bytes(prefix)
    with pytest.raises(ValueError, match="missing"):
        formal.run(tmp_path, "first", ("A",))


def test_acceptance_thresholds_and_distinct_zero_target():
    rows = []
    for mode, scope in product(("native", "deadline"), ("all", "CDF", *"ABCDEF")):
        rows.append(dict(algorithm="Lite-Guide", mode=mode, scenario=scope,
                         n={"all": 180, "CDF": 90}.get(scope, 30),
                         reached={"all": 157, "CDF": 89, "B": 15}.get(scope, 30),
                         collision=int(mode == "deadline"), continuous_only=0,
                         episode_mean_ms=3., episode_p95_mean_ms=8.,
                         miss_rate=.01 if scope == "all" else .03, net_loss=3))
    data = pd.DataFrame(rows)
    checks = acceptance(data, "first")
    assert checks[~checks.passed].target.tolist() == ["stretch", "zero"]
    data.loc[data.scenario.eq("all"), "reached"] = 154
    data.loc[data.scenario.eq("F"), "miss_rate"] = .030001
    data.loc[data["mode"].eq("deadline"), "collision"] = 2
    checks = acceptance(data, "second")
    assert checks[~checks.passed].metric.tolist() == ["miss_rate", "collision", "collision"]
    with pytest.raises(ValueError, match="denominators"):
        acceptance(data.assign(n=30), "first")


def test_merge_nullable_crossing_data_without_changing_values():
    fields = ["crossing_min_clearance_m", "crossing_time_s", "crossing_obstacle_index"]
    blocks = [pd.DataFrame([[None]*3], columns=fields),
              pd.DataFrame([[-.000065, 5.82, 1]], columns=fields)]
    result = formal.merge_blocks(blocks, "second")
    assert result.iloc[0][fields].isna().all()
    assert result.iloc[1][fields].tolist() == [-.000065, 5.82, 1]
    assert result.batch.eq("second").all()
