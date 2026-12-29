"""Phase 9.6 entry point tests. Actual simulator calls use development seed zero only."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments import benchmark
from scripts import phase9_ablation as blocks
from scripts import phase9_blind as blind


def test_check_only_is_safe_and_matches_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, "OUT", tmp_path / "results")
    monkeypatch.setattr(blind, "schedule", lambda *args: pytest.fail("scheduled a trial"))
    monkeypatch.setattr(blocks, "run_episode", lambda *args, **kwargs: pytest.fail("ran a trial"))
    blind.main(["--check"])
    for args in ([], ["--run", "--check"], ["--run", "--analyze"]):
        with pytest.raises(SystemExit):
            blind.main(args)
    with pytest.raises(ValueError, match="snapshot"):
        blind.main(["--analyze"])
    assert not blind.OUT.exists()
    spec = blind.design()
    assert "batches" not in spec
    assert spec["variants"]["Lite-Guide"] == dict(spec["variants"]["BARA-Lite"],
                                                 narrow_guidance=True)
    assert spec["effective"]["mc_checkpoints"] == [128]
    assert (spec["seed_first"], spec["seed_last"]) == (2000, 2029)
    assert spec["streams"] == dict(control=31, risk=32, order=96)
    assert spec["acceptance"]["native"]["min_reached"] == dict(all=165, B=15, E=30, CDF=89)


@pytest.fixture
def development(tmp_path, monkeypatch):
    spec = blind.design()
    spec.update(seed_first=0, seed_last=0)
    spec["config"]["simulation"]["max_steps"] = 2
    monkeypatch.setattr(blind, "OUT", tmp_path)
    monkeypatch.setattr(blind, "design", lambda: spec)
    return spec


def test_full_synthetic_schedule(development):
    spec = dict(development, seed_last=29)
    arms = list(product(spec["algorithms"], ("native", "deadline")))
    for i, scene in enumerate("ABCDEF"):
        rows = list(blind.schedule(spec, scene))
        assert len(rows) == len(set(key for key, _ in rows)) == 420
        for seed in range(30):
            order = np.random.default_rng([96, i, seed]).permutation(14)
            assert rows[14*seed:14*(seed+1)] == [
                ((scene, seed, *arms[j]), pos) for pos, j in enumerate(order, 1)]


def test_no_foreign_snapshot_or_later_scene_after_gap(development, tmp_path, monkeypatch):
    monkeypatch.setattr(blocks, "run_episode", lambda *args, **kwargs: pytest.fail("ran a trial"))
    foreign = tmp_path / "foreign"
    foreign.touch()
    with pytest.raises(ValueError, match="empty"):
        blind.run()
    foreign.unlink()
    blind._config(create=True)
    (tmp_path / "actions_F.csv.gz").touch()
    with pytest.raises(ValueError, match="out-of-order"):
        blind.run()
    snapshot = tmp_path / "config.yaml"
    saved = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
    saved["acceptance"]["native"]["min_reached"]["all"] -= 1
    snapshot.write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        blind.run()


def test_resume_audit_and_publish_synthetic_batch(development, tmp_path, monkeypatch):
    original = blocks.run_episode
    keys = []
    ticks = iter([0, 8_000_000, 10_000_000, 18_000_001] * 84)
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))

    def interrupted(scene, seed, name, *args, **kwargs):
        assert seed == 0
        if len(keys) == 71 and not resumed:
            raise InterruptedError
        keys.append((scene, seed, name, kwargs["deadline_ms"]))
        return original(scene, seed, name, *args, **kwargs)

    monkeypatch.setattr(blocks, "run_episode", interrupted)
    resumed = False
    with pytest.raises(InterruptedError):
        blind.main(["--run"])
    trace = tmp_path / "actions_F.csv.gz"
    prefix = trace.read_bytes()
    with trace.open("ab") as stream:
        stream.write(b"uncommitted")
    with monkeypatch.context() as guard:
        guard.setattr(blind, "audit_scene", lambda *a, **k: pytest.fail("partial replay"))
        with pytest.raises(ValueError, match="incomplete scene F"):
            blind.main(["--analyze"])
    assert not (tmp_path / "summary.csv").exists()
    resumed = True
    blind.main(["--run"])
    blind.main(["--run"])
    assert len(keys) == len(set(keys)) == 84 and trace.read_bytes().startswith(prefix)
    assert not (tmp_path / "episodes.csv").exists()

    # Replay the 84 real two-step episodes and expand the audited rows into
    # 30 synthetic clusters for the full inference and publishing pipeline.
    original_audit = blind.audit_scene
    original_schedule = blind.schedule

    def expanded(*args, **kwargs):
        real = original_audit(*args, **kwargs)
        assert real.seed.eq(0).all() and real.timeout.eq(1).all()
        assert real.loc[real["mode"] == "deadline", "deadline_misses"].eq(1).all()
        return pd.concat([real.assign(seed=i) for i in range(30)], ignore_index=True)

    monkeypatch.setattr(blind, "audit_scene", expanded)
    monkeypatch.setattr(blind, "schedule", lambda spec, scene: original_schedule(development, scene))
    monkeypatch.setattr(blind, "_config", lambda: dict(development, seed_last=29))
    blind.main(["--analyze"])
    blind.main(["--analyze"])
    for name, n in {"episodes": 2520, "failures": 2520, "summary": 112,
                    "comparisons": 24, "acceptance": 19}.items():
        table = pd.read_csv(tmp_path / f"{name}.csv")
        assert len(table) == n and table.batch.eq("blind").all()
    trace.write_bytes(prefix)
    with pytest.raises(ValueError, match="missing committed"):
        blind.analyze()
