from experiments.research.combined_inference_evaluation import evaluate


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


def test_combined_evaluator_rejects_same_development_and_holdout():
    cohort = {"cohort_id": "same", "model": "model", "model_revision": "revision",
              "summary_sha256": "c" * 64, "rows": [baseline_row(i) for i in range(10)]}
    try:
        evaluate(cohort, cohort)
    except ValueError as exc:
        assert "independent" in str(exc)
    else:
        raise AssertionError("expected independent-cohort validation")
