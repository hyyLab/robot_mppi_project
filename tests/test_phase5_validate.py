import csv

import numpy as np
import pytest

from scripts.phase5_validate import CASES, VARIANTS, check_pairing, run_episode, validate, validation_config


def short_config():
    cfg = validation_config()
    cfg["simulation"]["max_steps"] = 3
    cfg["mppi"].update(num_samples=4, horizon=4)
    return cfg


def test_paired_validation_export_and_actual_switches(tmp_path):
    cfg = short_config()
    rows = validate(cfg, tmp_path, (0, 1))
    with (tmp_path / "phase5_extension.csv").open(encoding="utf-8", newline="") as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == len(rows) == 16
    assert {(r["scenario"], r["variant"], int(r["seed"])) for r in saved} == {
        (s, v, seed) for s, variants in CASES.items() for v in variants for seed in (0, 1)
    }
    for r in rows:
        assert r["outcome"] == "timeout" and r["steps"] == 3
        assert r["risk_budget_enabled"] and r["budget_strategy"] == "threshold"
        assert (r["adaptive_exploration"], r["escape_enabled"]) == VARIANTS[r["variant"]]
        assert r["mc_checkpoints"] == "128/384"
        assert r["guided_steps"] == r["escape_count"] == 0
        assert r["first_escape_step"] is r["first_recovery_step"] is None
        assert r["plan_time_mean_ms"] >= 0
        assert r["variance_scale_mean"] == (0.5 if r["adaptive_exploration"] else 1)
        variances = np.square(cfg["mppi"]["noise_sigma"]) * r["variance_scale_mean"]
        np.testing.assert_allclose([r["variance_v_mean"], r["variance_w_mean"]], variances)
    assert (tmp_path / "phase5_extension.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_mismatched_environment_detected():
    cfg = short_config()
    runs = {"budget": run_episode("B", 0, "budget", cfg),
            "explore": run_episode("B", 1, "explore", cfg)}
    with pytest.raises(AssertionError, match="unpaired"):
        check_pairing("B", runs)
