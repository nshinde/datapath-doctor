from experiments.research.combined_inference_evaluation import evaluate, resolve_run_directory


def baseline_row(index):
    return {"model_load_s": 4.0 + index * 0.01,
            "cpu_psi_some_fraction": 0.1,
            "process_runnable_wait_fraction": 0.1 + index * 0.005,
            "run_id": f"base-{index}"}


def test_combined_evaluator_uses_frozen_no_fault_baselines():
    dev = {"cohort_id": "dev", "model": "model", "model_revision": "revision",
           "summary_sha256": "a" * 64,
           "rows": [baseline_row(i) for i in range(10)]}
    rows = []
    for block in range(1, 6):
        for condition in ("baseline", "storage", "cpu", "combined", "recovery"):
            has_cpu = condition in {"cpu", "combined"}
            rows.append({"block": block, "condition": condition,
                         "cpu_treatment_verified": has_cpu,
                         "storage_treatment_verified": condition in {"storage", "combined"},
                         "model_load_s": 5.0 if has_cpu else 4.05,
                         "cpu_psi_some_fraction": 0.1,
                         "process_runnable_wait_fraction": 0.5 if has_cpu else 0.1,
                         "run_id": f"{condition}-{block}"})
    holdout = {"cohort_id": "holdout", "model": "model", "model_revision": "revision",
               "summary_sha256": "b" * 64, "rows": rows}
    result = evaluate(dev, holdout)
    engine = result["methods"]["evidence_engine"]
    assert engine["tp"] == 10 and engine["fp"] == 0
    assert engine["tn"] == 15 and engine["fn"] == 0
    assert engine["top_1_localization_accuracy"] == 1.0
    assert result["methods"]["independent_scheduler_threshold"]["f1"] == 1.0
    gated = result["methods"]["evidence_engine_with_drift_gate"]
    assert result["calibration"]["heldout_healthy_control_assessment"]["status"] == "stable"
    assert gated["tp"] == 10 and gated["fp"] == 0
    contemporaneous = result["contemporaneous_control_evaluation"]
    assert contemporaneous["scored_trial_count"] == 20
    local_engine = contemporaneous["methods"]["contemporaneous_evidence_engine"]
    assert local_engine["tp"] == 10 and local_engine["fp"] == 0


def test_combined_evaluator_abstains_when_healthy_controls_shift():
    dev = {"cohort_id": "dev", "model": "model", "model_revision": "revision",
           "summary_sha256": "a" * 64, "rows": [baseline_row(i) for i in range(10)]}
    rows = []
    for block in range(1, 6):
        for condition in ("baseline", "storage", "cpu", "combined", "recovery"):
            has_cpu = condition in {"cpu", "combined"}
            is_control = condition == "baseline"
            rows.append({"block": block, "condition": condition,
                         "cpu_treatment_verified": has_cpu,
                         "storage_treatment_verified": condition in {"storage", "combined"},
                         "model_load_s": 6.0 if is_control else (7.0 if has_cpu else 6.0),
                         "cpu_psi_some_fraction": 0.6 if is_control else 0.5,
                         "process_runnable_wait_fraction": 0.8 if is_control else (1.0 if has_cpu else 0.8),
                         "run_id": f"{condition}-{block}"})
    holdout = {"cohort_id": "shifted", "model": "model", "model_revision": "revision",
               "summary_sha256": "b" * 64, "rows": rows}
    result = evaluate(dev, holdout)
    assert result["calibration"]["heldout_healthy_control_assessment"]["status"] == "drift"
    gated = result["methods"]["evidence_engine_with_drift_gate"]
    assert gated["tp"] == 0 and gated["fp"] == 0 and gated["fn"] == 10
    assert gated["false_positive_rate"] == 0.0
    assert gated["positive_abstention_rate"] == 1.0
    local_engine = result["contemporaneous_control_evaluation"]["methods"][
        "contemporaneous_evidence_engine"]
    assert local_engine["tp"] == 10 and local_engine["fp"] == 0
    assert local_engine["fn"] == 0 and local_engine["tn"] == 10


def test_combined_evaluator_rejects_same_development_and_holdout():
    cohort = {"cohort_id": "same", "model": "model", "model_revision": "revision",
              "summary_sha256": "c" * 64, "rows": [baseline_row(i) for i in range(10)]}
    try:
        evaluate(cohort, cohort)
    except ValueError as exc:
        assert "independent" in str(exc)
    else:
        raise AssertionError("expected independent-cohort validation")


def test_resolve_run_directory_supports_relocated_complete_cohort(tmp_path):
    cohort = tmp_path / "cohort-copy"
    trial = cohort / "01-cpu-run-id"
    trial.mkdir(parents=True)
    resolved = resolve_run_directory(cohort, "/lambda/old/runs/01-cpu-run-id")
    assert resolved == trial


def test_resolve_run_directory_rejects_missing_relocated_trial(tmp_path):
    try:
        resolve_run_directory(tmp_path / "cohort-copy", "/lambda/old/runs/missing")
    except FileNotFoundError as exc:
        assert "cohort-local path" in str(exc)
    else:
        raise AssertionError("expected missing relocated trial to fail")
