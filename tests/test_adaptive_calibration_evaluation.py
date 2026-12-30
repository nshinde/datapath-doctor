from experiments.research.adaptive_calibration_evaluation import (
    _attested_healthy, _metrics, _paired_effect,
)


def test_only_verified_no_helper_baseline_is_a_healthy_probe():
    baseline = {"condition": "baseline", "cpu_treatment_verified": False,
                "storage_treatment_verified": False}
    assert _attested_healthy(baseline)
    assert not _attested_healthy({**baseline, "condition": "recovery"})
    assert not _attested_healthy({**baseline, "cpu_treatment_verified": True})
    assert not _attested_healthy({**baseline, "storage_treatment_verified": True})


def test_cpu_metrics_include_storage_only_trials_as_negative_controls():
    rows = [
        {"ground_truth_cpu": True, "predictions": {"cpu": True}},
        {"ground_truth_cpu": True, "predictions": {"cpu": False}},
        {"ground_truth_cpu": False, "predictions": {"cpu": True}},
        {"ground_truth_cpu": False, "predictions": {"cpu": False}},
    ]
    result = _metrics(rows, "cpu")
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 1)
    assert result["precision"] == result["recall"] == 0.5
    assert result["false_positive_rate"] == 0.5


def test_paired_effect_keeps_distribution_and_deterministic_block_bootstrap():
    values = [0.2, 0.4, 0.3, 0.5, 0.1]
    first = _paired_effect(values, seed=91, draws=1000)
    second = _paired_effect(values, seed=91, draws=1000)
    assert first == second
    assert first["count"] == 5
    assert first["median"] == 0.3
    assert first["min"] == 0.1 and first["max"] == 0.5
    assert len(first["median_bootstrap_95pct"]) == 2
