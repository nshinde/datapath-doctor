from experiments.research.run_storage_contention_cohort import (
    MAX_SECONDS,
    MAX_FAULT_BYTES,
    advise_model_weights_cold,
    balanced_order,
    direct_read_helper_script,
    distribution,
)


def test_storage_contention_order_is_balanced_and_reproducible():
    order = balanced_order(5, 7301)
    assert order == balanced_order(5, 7301)
    assert len(order) == 15
    for block in range(1, 6):
        assert {condition for current, condition in order if current == block} == {
            "baseline", "fault", "recovery"
        }


def test_storage_fault_byte_cap_is_two_payload_passes():
    assert MAX_FAULT_BYTES == 512 * 1024 * 1024


def test_storage_startup_timeout_covers_cold_model_startup():
    assert MAX_SECONDS == 60


def test_cache_advice_is_scoped_to_safetensors_files(tmp_path, monkeypatch):
    from experiments.research import run_storage_contention_cohort as cohort

    weight = tmp_path / "model.safetensors"
    other = tmp_path / "config.json"
    weight.write_bytes(b"weights")
    other.write_text("{}")
    observed = []
    monkeypatch.setattr(cohort.os, "posix_fadvise",
                        lambda fd, offset, length, advice: observed.append((offset, length, advice)),
                        raising=False)
    monkeypatch.setattr(cohort.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    records = advise_model_weights_cold(tmp_path)
    assert [record["path"] for record in records] == [str(weight)]
    assert observed == [(0, 0, 4)]


def test_direct_read_helper_rewinds_for_second_payload_pass():
    script = direct_read_helper_script()
    assert "range(128)" in script
    assert "if i==64: os.lseek(fd,0,os.SEEK_SET)" in script
    assert "os.O_DIRECT" in script


def test_distribution_preserves_sample_count_and_robust_summary():
    result = distribution([1, 2, 8])
    assert result == {"count": 3, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 8.0}
