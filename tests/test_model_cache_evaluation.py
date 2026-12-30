from experiments.research.model_cache_evaluation import evaluate


def row(block, condition, seconds, read_fraction):
    return {"block": block, "condition": condition,
            "cache_state": "verified-cold" if condition == "cold" else "verified-warm",
            "model_load_s": seconds, "model_weight_read_fraction": read_fraction,
            "model_bytes": 1000, "run_id": f"{condition}-{block}",
            "manifest_sha256": "a" * 64, "raw_sha256": "b" * 64}


def test_cache_evaluation_uses_separate_warm_development_controls():
    development = {"cohort_id": "development", "model": "public-model",
                   "model_revision": "revision", "model_bytes": 1000,
                   "summary_sha256": "c" * 64,
                   "rows": [row(i, "warm", 3.6 + i * 0.02, 0.0) for i in range(5)]}
    holdout = {"cohort_id": "holdout", "model": "public-model",
               "model_revision": "revision", "model_bytes": 1000,
               "summary_sha256": "d" * 64,
               "rows": ([row(i, "cold", 4.2 + i * 0.02, 1.0) for i in range(1, 6)] +
                        [row(i, "warm", 3.6 + i * 0.02, 0.0) for i in range(1, 6)])}
    result = evaluate(development, holdout)
    engine = result["methods"]["evidence_engine"]
    assert result["development_warm_control_count"] == 5
    assert engine["tp"] == 5 and engine["fp"] == 0
    assert engine["tn"] == 5 and engine["fn"] == 0
    assert engine["top_1_localization_accuracy"] == 1.0
    assert result["methods"]["independent_read_threshold"]["f1"] == 1.0
