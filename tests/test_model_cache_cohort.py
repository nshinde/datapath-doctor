from experiments.research.run_model_cache_cohort import condition_verified


def test_model_cache_condition_requires_every_weight_file_to_match():
    cold = [{"fraction": 0.0}, {"fraction": 0.01}]
    warm = [{"fraction": 1.0}, {"fraction": 0.99}]
    assert condition_verified("cold", cold)
    assert condition_verified("warm", warm)
    assert not condition_verified("cold", [{"fraction": 0.0}, {"fraction": 0.02}])
    assert not condition_verified("warm", [{"fraction": 1.0}, {"fraction": 0.98}])


def test_model_cache_condition_rejects_empty_or_unknown_state():
    assert not condition_verified("cold", [])
    assert not condition_verified("warm", [])
    assert not condition_verified("unknown", [{"fraction": 1.0}])
