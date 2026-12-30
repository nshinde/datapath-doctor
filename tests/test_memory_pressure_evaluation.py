from experiments.research import memory_pressure_evaluation as evaluation


def trial(block, condition, model_load_s, psi, events, verified):
    return {
        "block": block, "condition": condition, "status": "completed",
        "model_load_s": model_load_s,
        "cgroup_memory_psi_some_fraction": psi,
        "cgroup_memory_high_events_delta": events,
        "helper_rss_bytes": 5 * 1024**3 if verified else None,
        "allocation_verified": verified,
        "ground_truth_pressure": condition == "fault" and verified and events > 0,
        "run_id": f"{block}-{condition}", "manifest_sha256": "a" * 64,
        "raw_sha256": "b" * 64, "child_manifest_sha256": "c" * 64,
        "child_raw_sha256": "d" * 64,
    }


def test_heldout_memory_evaluation_uses_development_controls(monkeypatch, tmp_path):
    development = [trial(block, condition, value, 0.0, 0, False)
                   for block in range(1, 6)
                   for condition, value in (("baseline", 4.2), ("recovery", 4.3))]
    holdout = [trial(block, "fault", 4.8, 0.05, 100, True)
               for block in range(1, 6)]
    holdout += [trial(block, "baseline", 4.25, 0.0, 0, False)
                for block in range(1, 6)]
    holdout += [trial(block, "recovery", 4.3, 0.0, 0, False)
                for block in range(1, 6)]
    monkeypatch.setattr(evaluation, "load_trials",
                        lambda directory, schema: development if directory == tmp_path / "dev" else holdout)

    result = evaluation.evaluate(tmp_path / "dev", tmp_path / "heldout", tmp_path / "schema")

    assert result["development_control_count"] == 10
    assert result["heldout_ground_truth_positive_count"] == 5
    for method in ("phase_timing_only", "independent_psi_threshold", "evidence_engine"):
        assert result["methods"][method]["tp"] == 5
        assert result["methods"][method]["fp"] == 0
        assert result["methods"][method]["tn"] == 10
        assert result["methods"][method]["fn"] == 0
    assert result["methods"]["evidence_engine"]["top_1_localization_accuracy"] == 1
    assert result["methods"]["evidence_engine"]["positive_abstention_rate"] == 0
    assert result["online_detection_latency_ms"] is None


def test_current_control_memory_evaluation_excludes_calibration_controls(monkeypatch, tmp_path):
    controls = [trial(block, "baseline", 10 + block * 0.2, 0.01 + block * 0.002, 0, False)
                for block in range(1, 6)]
    faults = [trial(block, "fault", 12.0 if block < 5 else 10.9, 0.10, 100, True)
              for block in range(1, 6)]
    recoveries = [trial(block, "recovery", 10.3, 0.012, 0, False)
                  for block in range(1, 6)]
    monkeypatch.setattr(evaluation, "load_trials",
                        lambda directory, schema: controls + faults + recoveries)

    result = evaluation.evaluate_current_controls(tmp_path / "cohort", tmp_path / "schema")

    assert result["calibration_control_count"] == 5
    assert result["scored_trial_count"] == 10
    assert result["heldout_ground_truth_positive_count"] == 5
    assert result["methods"]["independent_psi_threshold"]["tp"] == 5
    assert result["methods"]["independent_psi_threshold"]["fp"] == 0
    assert result["methods"]["evidence_engine"]["tp"] == 4
    assert result["methods"]["evidence_engine"]["fn"] == 1
