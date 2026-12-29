import pandas as pd
import pytest

from experiments.benchmark import build_planner
from experiments.scenarios import ALGORITHM_NAMES
from scripts import phase9_ablation as ab


def test_registered_switches_and_order():
    cfg = ab.load_config()
    assert len(ALGORITHM_NAMES) == 7
    for name, flag in ab.LITE_DISABLED.items():
        p = build_planner(name, 0, cfg)
        assert not getattr(p, flag) and p.narrow is None
        assert all(getattr(p, k) for k in ab.LITE_DISABLED.values() if k != flag)
        assert p.risk_evaluator.checkpoints == (128,)
    for scene in ab.SCENARIO_NAMES:
        order = list(ab.schedule(scene))
        assert order == list(ab.schedule(scene))
        assert len({key for key, pos in order}) == 240
        assert {key[1] for key, pos in order} == set(range(10))
    assert len(ab.design(cfg)["pairs"]) == 13


def test_resume_and_audit(tmp_path, monkeypatch):
    cfg = ab.load_config()
    cfg["simulation"]["max_steps"] = 2
    monkeypatch.setattr(ab, "load_config", lambda: cfg)
    monkeypatch.setattr(ab, "SEEDS", (0,))
    monkeypatch.setattr(ab, "SCENARIO_NAMES", ("B",))
    original = ab.run_episode
    calls = []

    def interrupted(*args, **kwargs):
        if len(calls) == 4:
            raise InterruptedError
        calls.append(args[:3])
        return original(*args, **kwargs)

    monkeypatch.setattr(ab, "run_episode", interrupted)
    with pytest.raises(InterruptedError):
        ab.run(tmp_path, ("B",))
    path = tmp_path / "actions_B.csv.gz"
    prefix = path.read_bytes()
    with path.open("ab") as out:
        out.write(b"uncommitted")
    monkeypatch.setattr(ab, "run_episode", original)
    ab.run(tmp_path, ("B",))
    saved = path.read_bytes()
    assert saved.startswith(prefix)
    ab.run(tmp_path, ("B",))
    assert path.read_bytes() == saved
    ab.analyze(tmp_path)
    ab.analyze(tmp_path)
    assert len(pd.read_csv(tmp_path / "episodes.csv")) == 24
    assert len(pd.read_csv(path)) == 48
    cfg["simulation"]["max_steps"] = 3
    with pytest.raises(ValueError, match="configuration"):
        ab.run(tmp_path, ("B",))
    cfg["simulation"]["max_steps"] = 2
    path.write_bytes(prefix)
    with pytest.raises(ValueError, match="missing"):
        ab.run(tmp_path, ("B",))
