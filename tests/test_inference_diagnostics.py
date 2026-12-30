import pytest

from datapath_doctor.inference_diagnostics import (
    InferenceTrial,
    RobustBand,
    Signal,
    assess_calibration,
    diagnose,
    fit_baseline,
)


def baseline_trials():
    return [
        InferenceTrial(
            phase_s={"storage_read": value, "first_token": 0.02},
            signals={
                "storage_fetch_bytes": Signal(0.0, "proc_io", unit="bytes"),
                "io_psi_some": Signal(0.0, "psi", unit="percent"),
            }, trial_id=str(i),
        )
        for i, value in enumerate((1.0, 1.1, 0.9, 1.05, 0.95))
    ]


def test_robust_band_requires_independent_baseline_trials():
    with pytest.raises(ValueError, match="five"):
        RobustBand.fit([1, 2, 3, 4])
    band = RobustBand.fit([1, 1.1, 0.9, 1.05, 0.95])
    assert band.is_high_outlier(2.0)
    assert not band.is_high_outlier(1.1)


def test_calibration_assessment_accepts_matching_healthy_probes():
    historical = baseline_trials()
    assessment = assess_calibration(fit_baseline(historical), historical)
    assert assessment.status == "stable"
    assert assessment.shifted_metrics == ()


def test_calibration_drift_gate_abstains_across_shifted_evidence_families():
    baseline = fit_baseline(baseline_trials())
    healthy_controls = [InferenceTrial(
        {"storage_read": 4.0 + i * 0.05, "first_token": 0.02},
        {"storage_fetch_bytes": Signal(1024.0, "proc_io", unit="bytes"),
         "io_psi_some": Signal(0.0, "psi", unit="percent")},
    ) for i in range(5)]
    assessment = assess_calibration(baseline, healthy_controls)
    assert assessment.status == "drift"
    finding = diagnose(healthy_controls[0], baseline, calibration=assessment)[0]
    assert finding.category == "calibration_health"
    assert finding.classification == "abstain"
    assert "phase.storage_read" in finding.evidence["shifted_metrics"]


def test_calibration_assessment_abstains_when_probe_evidence_is_missing():
    baseline = fit_baseline(baseline_trials())
    probes = [InferenceTrial({"storage_read": 1.0}, {}) for _ in range(5)]
    assessment = assess_calibration(baseline, probes)
    assert assessment.status == "unsupported"
    assert diagnose(probes[0], baseline, calibration=assessment)[0].classification == "abstain"


def test_fit_baseline_omits_unobservable_or_under_sampled_metrics():
    trials = baseline_trials()[:4]
    trials.append(InferenceTrial(
        {"storage_read": 1.0},
        {"storage_fetch_bytes": Signal(None, "virtiofs", "unsupported")},
    ))
    bands = fit_baseline(trials)
    assert "phase.storage_read" in bands
    assert "signal.storage_fetch_bytes" not in bands


def test_correlated_phase_and_independent_io_signal_names_candidate():
    baseline = fit_baseline(baseline_trials())
    trial = InferenceTrial(
        {"storage_read": 4.0},
        {"storage_fetch_bytes": Signal(268435456.0, "proc_io", unit="bytes"),
         "io_psi_some": Signal(0.0, "psi", unit="percent")},
    )
    findings = diagnose(trial, baseline)
    storage = next(item for item in findings if item.category == "storage")
    assert storage.classification == "root_cause_candidate"
    assert storage.confidence == "corroborated"
    assert storage.evidence["corroborating_signals"] == ["storage_fetch_bytes"]


def test_virtiofs_unknown_cache_observability_forces_abstention():
    baseline = fit_baseline(baseline_trials())
    trial = InferenceTrial(
        {"storage_read": 4.0},
        {"storage_fetch_bytes": Signal(None, "proc_io", "unsupported", "bytes"),
         "io_psi_some": Signal(None, "psi", "missing", "percent")},
    )
    storage = next(item for item in diagnose(trial, baseline) if item.category == "storage")
    assert storage.classification == "abstain"
    assert storage.confidence == "unsupported"


def test_lifecycle_slowdown_without_subsystem_evidence_is_symptom():
    trials = [InferenceTrial({"first_token": v}, {}) for v in (0.02, 0.021, 0.019, 0.02, 0.022)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial({"first_token": 0.2}, {}), baseline)
    symptom = next(item for item in findings if item.category == "lifecycle_latency")
    assert symptom.classification == "symptom"


def test_aligned_cpu_pressure_supports_slow_model_load_candidate():
    trials = [InferenceTrial(
        {"model_load": value},
        {"cpu_psi_some_fraction": Signal(psi, "proc_pressure_cpu", "observed", "fraction")},
    ) for value, psi in ((4.0, 0.0), (4.1, 0.0), (3.9, 0.0), (4.05, 0.0), (3.95, 0.0))]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 5.0},
        {"cpu_psi_some_fraction": Signal(0.2, "proc_pressure_cpu", "observed", "fraction")},
    ), baseline)
    candidate = next(item for item in findings if item.category == "cpu_model_load")
    assert candidate.classification == "root_cause_candidate"


def test_process_scheduler_wait_alone_supports_slow_model_load_candidate():
    trials = [InferenceTrial(
        {"model_load": value},
        {"process_runnable_wait_fraction": Signal(wait, "schedstat", "observed", "fraction")},
    ) for value, wait in ((4.0, 0.0), (4.1, 0.0), (3.9, 0.0), (4.05, 0.0), (3.95, 0.0))]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 5.0},
        {"process_runnable_wait_fraction": Signal(0.4, "schedstat", "observed", "fraction")},
    ), baseline)
    candidate = next(item for item in findings if item.category == "cpu_model_load")
    assert candidate.classification == "root_cause_candidate"
    assert candidate.evidence["corroborating_signals"] == ["process_runnable_wait_fraction"]


def test_cgroup_memory_pressure_supports_slow_model_load_candidate():
    trials = [InferenceTrial(
        {"model_load": value},
        {"cgroup_memory_psi_some_fraction": Signal(0.0, "cgroup_memory.pressure", "observed", "fraction")},
    ) for value in (4.0, 4.1, 3.9, 4.05, 3.95)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 5.0},
        {"cgroup_memory_psi_some_fraction": Signal(0.2, "cgroup_memory.pressure", "observed", "fraction")},
    ), baseline)
    candidate = next(item for item in findings if item.category == "memory_model_load")
    assert candidate.classification == "root_cause_candidate"


def test_verified_model_weight_reads_support_slow_model_load_candidate():
    trials = [InferenceTrial(
        {"model_load": value},
        {"model_weight_read_fraction": Signal(0.0, "proc_io/model_bytes", "observed", "ratio")},
    ) for value in (3.57, 3.65, 3.70, 3.72, 3.75)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 4.27},
        {"model_weight_read_fraction": Signal(1.0, "proc_io/model_bytes", "observed", "ratio")},
    ), baseline)
    finding = next(item for item in findings if item.category == "storage_cache_model_load")
    assert finding.classification == "root_cause_candidate"
    assert finding.confidence == "corroborated"


def test_unknown_model_weight_read_telemetry_does_not_name_storage_cause():
    trials = [InferenceTrial(
        {"model_load": value},
        {"model_weight_read_fraction": Signal(0.0, "proc_io/model_bytes", "observed", "ratio")},
    ) for value in (3.57, 3.65, 3.70, 3.72, 3.75)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 4.27},
        {"model_weight_read_fraction": Signal(None, "proc_io/model_bytes", "unsupported", "ratio")},
    ), baseline)
    finding = next(item for item in findings if item.category == "storage_cache_model_load")
    assert finding.classification == "abstain"
    assert finding.confidence == "unsupported"


def test_slow_model_load_with_normal_system_psi_remains_a_symptom():
    trials = [InferenceTrial(
        {"model_load": value},
        {"cpu_psi_some_fraction": Signal(0.1, "proc_pressure_cpu", "observed", "fraction")},
    ) for value in (4.0, 4.1, 3.9, 4.05, 3.95)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 5.0},
        {"cpu_psi_some_fraction": Signal(0.1, "proc_pressure_cpu", "observed", "fraction")},
    ), baseline)
    candidate = next(item for item in findings if item.category == "cpu_model_load")
    assert candidate.classification == "symptom"
    assert candidate.confidence == "insufficient"


def test_abnormal_subsystem_signal_without_phase_slowdown_is_factor():
    trials = [InferenceTrial(
        {"model_load": value},
        {"cpu_psi_some_fraction": Signal(0.0, "proc_pressure_cpu", "observed", "fraction")},
    ) for value in (4.0, 4.1, 3.9, 4.05, 3.95)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"model_load": 4.0},
        {"cpu_psi_some_fraction": Signal(0.2, "proc_pressure_cpu", "observed", "fraction")},
    ), baseline)
    candidate = next(item for item in findings if item.category == "cpu_model_load")
    assert candidate.classification == "contributing_factor"


def test_verified_request_overlap_localizes_queue_wait_without_gpu_claim():
    trials = [InferenceTrial(
        {"queue_wait": value, "device_execute": 0.019},
        {"outstanding_requests_ahead": Signal(0.0, "enqueue_completion_timestamps", "observed", "requests")},
    ) for value in (0.00004, 0.00005, 0.00006, 0.00007, 0.00008)]
    baseline = fit_baseline(trials)
    findings = diagnose(InferenceTrial(
        {"queue_wait": 0.02, "device_execute": 0.019},
        {"outstanding_requests_ahead": Signal(1.0, "enqueue_completion_timestamps", "observed", "requests")},
    ), baseline)
    queueing = next(item for item in findings if item.category == "queueing")
    assert queueing.classification == "root_cause_candidate"
    assert queueing.evidence["corroborating_signals"] == ["outstanding_requests_ahead"]
    assert all(item.category != "device_execution" for item in findings)

