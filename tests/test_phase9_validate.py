"""The pilot design and latency accounting, with a synthetic trace."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import phase9_validate as pilot


def test_paired_schedule():
    expected = set(product(pilot.ALGORITHMS, pilot.MODES))
    orders = []
    for scene, seed in product(pilot.SCENARIO_NAMES, pilot.SEEDS):
        order = pilot.block_order(scene, seed)
        assert order == pilot.block_order(scene, seed)
        assert len(order) == 8 and set(order) == expected
        orders.append(tuple(order))
    assert len(orders) == 18 and len(set(orders)) > 1


def test_pilot_raw_outputs_and_weighting(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "SCENARIO_NAMES", ("F",))
    monkeypatch.setattr(pilot, "SEEDS", (0, 1))

    def fake(scene, seed, algorithm, cfg, *, deadline_ms, trace):
        assert trace
        times = [8., 9., 10.] if seed == 0 else [20.]
        actions = [dict(step=i, planning_ms=t, source="brake" if deadline_ms and t > 8 else "plan")
                   for i, t in enumerate(times, start=1)]
        return dict(scenario=scene, seed=seed, algorithm=algorithm, steps=len(times), actions=actions,
                    reached=1, collision=0, timeout=0, continuous_collision=0,
                    planning_time_mean_ms=np.mean(times), planning_time_p95_ms=np.percentile(times, 95),
                    deadline_misses=sum(a["source"] == "brake" for a in actions))

    monkeypatch.setattr(pilot, "run_episode", fake)
    pilot.run(tmp_path)
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["seeds"] == [0, 1]
    episodes = pd.read_csv(tmp_path / "episodes.csv")
    assert len(episodes) == 16 and episodes.order_position.tolist() == list(range(1, 9)) * 2
    assert len(pd.read_csv(tmp_path / "actions.csv.gz")) == 32
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert len(summary) == 16 and summary.n.eq(2).all()
    assert summary.step_mean_ms.eq(11.75).all() and summary.episode_mean_ms.eq(14.5).all()
    assert summary.loc[summary["mode"] == "native", "miss_rate"].isna().all()
    limited = summary[summary["mode"] == "deadline"]
    assert limited.miss_rate.eq(.75).all() and limited.longest_brake_run.eq(2).all()
    with pytest.raises(ValueError, match="empty"):
        pilot.run(tmp_path)
