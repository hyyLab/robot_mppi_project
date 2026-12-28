from pathlib import Path

from scripts.phase4_validate import load_config, run_episode


def small_config():
    cfg = load_config()
    cfg["mppi"] = {**cfg["mppi"], "horizon": 4, "num_samples": 4}
    cfg["simulation"] = {**cfg["simulation"], "max_steps": 3}
    return cfg


def test_phase4_episode_records_native_and_wall_clock_metrics():
    cfg = small_config()
    native = run_episode("A", 0, "threshold", "native", cfg, wall_budget_ms=None)
    wall = run_episode("A", 0, "threshold", "wall_clock", cfg, wall_budget_ms=0.001)
    for row in (native, wall):
        assert row["scenario"] == "A"
        assert row["same_sample_reference"] == "uniform_384"
        assert row["ci_coverage_vs_1024"] == 1.0
        assert row["risk_error_mae_vs_1024"] == 0.0
        assert row["risk_evaluations_total"] == 0
    assert wall["wall_clock_fallback_actions"] >= 0

