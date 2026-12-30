from datapath_doctor.memory_allocation_analysis import psi_delta, psi_totals


def test_psi_totals_parse_cgroup_text_and_system_snapshots():
    text = "some avg10=0.00 avg60=0.00 avg300=0.00 total=15\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=3\n"
    assert psi_totals(text) == {"some": 15, "full": 3}
    assert psi_totals({"some": 10, "full": 2}) == {"some": 10, "full": 2}


def test_psi_delta_requires_both_observations_and_does_not_impute():
    assert psi_delta({"some": 10}, {"some": 25}) == 15
    assert psi_delta({"some": 10}, {}) is None
