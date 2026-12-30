import pytest

from datapath_doctor.inference_calibration import (
    VerifiedHealthyProbe, WorkloadCalibrationBank, WorkloadContext,
)
from datapath_doctor.inference_diagnostics import InferenceTrial, Signal


def context(**updates):
    values = {
        "model_id": "Qwen/Qwen2.5-0.5B", "model_revision": "rev-a",
        "dtype": "float16", "workload_kind": "startup",
        "workload_signature": "prompt=128;batch=1;warmup=1",
        "host_signature": "A100-SXM4-40GB;numa=1;driver=580.105.08",
        "software_signature": "torch=2.7.0;cuda=12.8",
    }
    values.update(updates)
    return WorkloadContext(**values)


def probe(ctx, index, model_load, psi=0.0):
    return VerifiedHealthyProbe(
        probe_id=f"probe-{index}", context=ctx,
        trial=InferenceTrial(
            {"model_load": model_load},
            {"cpu_psi_some_fraction": Signal(psi, "proc_pressure_cpu", unit="fraction")},
            trial_id=f"trial-{index}",
        ),
        sequence=index, observed_at_s=float(index),
        evidence_source="isolated_no_fault_canary", evidence_ref=f"run-{index}",
    )


def test_workload_context_key_is_exact_and_deterministic():
    base = context()
    assert base.key == context().key
    assert base.key != context(model_revision="rev-b").key
    assert base.key != context(workload_signature="prompt=512;batch=1;warmup=1").key
    assert base.key != context(host_signature="different-gpu-driver-numa").key


def test_profile_is_created_only_after_minimum_attested_healthy_probes():
    ctx = context()
    bank = WorkloadCalibrationBank(max_profile_age_s=100)
    for i, value in enumerate((4.0, 4.1, 3.9, 4.05), start=1):
        assert bank.add_verified_healthy_probe(probe(ctx, i, value)) is None
    profile = bank.add_verified_healthy_probe(probe(ctx, 5, 3.95))
    assert profile is not None
    assert profile.version == 1
    assert profile.bands["phase.model_load"].count == 5
    assert profile.probe_ids == tuple(f"probe-{i}" for i in range(1, 6))


def test_context_mismatch_stale_and_future_profile_all_abstain():
    ctx = context()
    bank = WorkloadCalibrationBank(max_profile_age_s=10)
    for i, value in enumerate((4.0, 4.1, 3.9, 4.05, 3.95), start=1):
        bank.add_verified_healthy_probe(probe(ctx, i, value))
    trial = InferenceTrial({"model_load": 8.0}, {})
    assert bank.diagnose(trial, ctx, now_s=20).abstained
    assert bank.diagnose(trial, ctx, now_s=4).abstained
    assert bank.diagnose(trial, context(model_revision="rev-b"), now_s=6).abstained
    assert bank.diagnose(trial, ctx).abstained  # caller must supply clock for expiry check


def test_rolling_update_is_chronological_and_rejects_duplicate_or_future_probes():
    ctx = context()
    bank = WorkloadCalibrationBank(minimum_probes=5, window_size=5, max_profile_age_s=None)
    for i, value in enumerate((4.0, 4.1, 3.9, 4.05, 3.95), start=1):
        bank.add_verified_healthy_probe(probe(ctx, i, value))
    first = bank.get_profile(ctx)
    assert first.version == 1
    with pytest.raises(ValueError, match="duplicate"):
        bank.add_verified_healthy_probe(probe(ctx, 5, 4.0))
    with pytest.raises(ValueError, match="sequence"):
        out_of_order = probe(ctx, 4, 4.0)
        bank.add_verified_healthy_probe(VerifiedHealthyProbe(
            probe_id="distinct-but-old", context=out_of_order.context,
            trial=out_of_order.trial, sequence=4, observed_at_s=4.0,
            evidence_source=out_of_order.evidence_source,
            evidence_ref=out_of_order.evidence_ref,
        ))
    updated = bank.add_verified_healthy_probe(probe(ctx, 6, 4.2))
    assert updated.version == 2
    assert updated.probe_ids == tuple(f"probe-{i}" for i in range(2, 7))


def test_runtime_diagnosis_does_not_mutate_calibration_profile():
    ctx = context()
    bank = WorkloadCalibrationBank(max_profile_age_s=100)
    for i, value in enumerate((4.0, 4.1, 3.9, 4.05, 3.95), start=1):
        bank.add_verified_healthy_probe(probe(ctx, i, value))
    before = bank.get_profile(ctx, now_s=5)
    decision = bank.diagnose(InferenceTrial(
        {"model_load": 8.0},
        {"cpu_psi_some_fraction": Signal(0.5, "proc_pressure_cpu", unit="fraction")},
    ), ctx, now_s=6)
    after = bank.get_profile(ctx, now_s=6)
    assert not decision.abstained
    assert decision.profile_version == before.version == after.version
    assert after.probe_ids == before.probe_ids
