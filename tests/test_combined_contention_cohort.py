from experiments.research.run_combined_contention_cohort import (
    CONDITIONS,
    balanced_order,
    distribution,
    same_filesystem,
    trial_fault_metadata,
    workload_name,
)
from datapath_doctor.combined_contention_analysis import (
    cohort_limitations,
    distribution as analysis_distribution,
    paired_effects,
)


def test_balanced_order_contains_all_five_conditions_per_block():
    order = balanced_order(4, 122)
    assert len(order) == 20
    assert order == balanced_order(4, 122)
    for block in range(1, 5):
        assert {condition for observed, condition in order if observed == block} == set(CONDITIONS)


def test_combined_fault_metadata_names_both_isolated_helpers():
    record = trial_fault_metadata("combined", (0, 1), 2)
    assert record["enabled"] is True
    assert record["kind"] == "paced_local_ext4_direct_read+single_cpu_contention"
    assert record["parameters"]["storage_bytes_max"] == 512 * 1024**2
    assert record["parameters"]["cpu_helper_affinity"] == [0]
    assert record["parameters"]["storage_helper_cpu"] == 2
    assert "no host-wide" in record["rollback"]


def test_individual_condition_metadata_does_not_claim_other_fault():
    storage = trial_fault_metadata("storage", (0, 1), 2)
    cpu = trial_fault_metadata("cpu", (0, 1), 2)
    assert storage["parameters"]["cpu_helper_affinity"] == []
    assert storage["parameters"]["storage_bytes_max"] > 0
    assert cpu["parameters"]["storage_bytes_max"] == 0
    assert cpu["parameters"]["cpu_helper_affinity"] == [0]


def test_distribution_retains_full_range_and_mad():
    assert distribution([2, 3, 4, 8, 9]) == {
        "count": 5, "median": 4.0, "mad": 2.0, "min": 2.0, "max": 9.0,
    }


def test_same_filesystem_guard_accepts_paths_on_one_filesystem(tmp_path):
    model = tmp_path / "model"
    payload = tmp_path / "payload"
    model.mkdir()
    payload.write_bytes(b"x")
    assert same_filesystem(model, payload)


def test_workload_name_tracks_model_size():
    assert workload_name("Qwen/Qwen2.5-0.5B") == "qwen2_5_0_5b_combined_cpu_storage_startup"
    assert workload_name("Qwen/Qwen2.5-7B") == "qwen2_5_7b_combined_cpu_storage_startup"


def test_paired_effects_calculates_additive_interaction():
    blocks = {
        1: {"baseline": 4.0, "storage": 4.1, "cpu": 4.5, "combined": 4.7, "recovery": 4.0},
        2: {"baseline": 4.1, "storage": 4.2, "cpu": 4.6, "combined": 4.8, "recovery": 4.1},
    }
    effects = paired_effects(blocks)
    assert effects["cpu_minus_baseline"]["values"] == [0.5, 0.5]
    assert [round(value, 8) for value in effects["combined_interaction"]["values"]] == [0.1, 0.1]
    del blocks[2]["storage"]
    try:
        paired_effects(blocks)
    except ValueError as error:
        assert "five conditions" in str(error)
    else:
        raise AssertionError("incomplete blocks should be rejected")


def test_analysis_distribution_ignores_unavailable_signal_values():
    assert analysis_distribution([1, None, 3]) == {
        "count": 2, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 3.0,
    }


def test_analysis_limitations_name_the_actual_model():
    limitations = cohort_limitations("Qwen/Qwen2.5-7B")
    assert "Qwen/Qwen2.5-7B" in limitations[0]
    assert any("do not estimate held-out accuracy" in item for item in limitations)
