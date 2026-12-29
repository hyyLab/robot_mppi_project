"""The ablation IDs describe planners, independently of scenario letters."""

from copy import deepcopy

import pytest

from algorithms.adaptive_mppi import AdaptiveMPPI
from algorithms.bara_mppi import BARAMPPI
from algorithms.drpa_mppi import DRPAMPPI
from algorithms.mppi import MPPI
from algorithms.risk_mppi import RiskMPPI
from experiments import ablation, benchmark


@pytest.mark.parametrize("variant, name, cls, flags", [
    ("A", "MPPI", MPPI, (False, False, False)),
    ("B", "RiskMPPI", RiskMPPI, (False, False, False)),
    ("C", "BARA-budget", BARAMPPI, (True, False, False)),
    ("D", "AdaptiveMPPI", AdaptiveMPPI, (False, True, False)),
    ("E", "DRPAMPPI", DRPAMPPI, (False, False, True)),
    ("F", "BARA-full", BARAMPPI, (True, True, True)),
])
def test_ablation_builds_expected_planner(variant, name, cls, flags):
    cfg = benchmark.load_config()
    original = deepcopy(cfg)
    assert ablation.ablation_algorithms([variant]) == (name,)
    planner_name, local = benchmark.planner_config(cfg, name)
    planner = benchmark.build_planner(planner_name, 0, local)
    assert type(planner) is cls
    assert (planner.num_samples, planner.horizon) == (32, 20)
    assert tuple(getattr(planner, k, False) for k in (
        "risk_budget_enabled", "adaptive_exploration", "escape_enabled")) == flags
    if cls is RiskMPPI:
        assert planner.mc_samples == 64
    if cls is BARAMPPI:
        assert planner.budget_strategy == "threshold" and planner.geometry_screen
        assert tuple(planner.risk_evaluator.checkpoints) == (128, 384)
    assert cfg == original


def test_ablation_order_and_invalid_variants():
    assert ablation.ablation_algorithms() == (
        "MPPI", "RiskMPPI", "BARA-budget", "AdaptiveMPPI", "DRPAMPPI", "BARA-full",
    )
    with pytest.raises(ValueError, match="unknown ablation"):
        ablation.ablation_algorithms(["C", "G"])


def test_run_ablation_uses_selected_planners_in_requested_scene(tmp_path):
    cfg = benchmark.load_config()
    cfg["simulation"]["max_steps"] = 2
    rows = ablation.run_ablation(scenarios=["mixed"], seeds=[3], variants=["F", "C", "A"],
                                 cfg=cfg, out=tmp_path)
    assert [(r["scenario"], r["seed"], r["algorithm"]) for r in rows] == [
        ("F", 3, "BARA-full"), ("F", 3, "BARA-budget"), ("F", 3, "MPPI"),
    ]
    assert all(r["steps"] == 2 for r in rows)
    assert (tmp_path / "phase5_benchmark_summary.csv").is_file()
