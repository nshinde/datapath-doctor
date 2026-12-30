from experiments.research.analyze_vllm_serving_cohort import analyze, distribution, paired_summary
import pytest


def metric(name, value):
    return {name: [f"{name}{{engine=\"0\"}} {value}"]}


def test_distribution_and_paired_bootstrap_are_deterministic():
    assert distribution([1, 2, 3]) == {
        "count": 3, "median": 2.0, "mad": 1.0, "range": [1.0, 3.0]}
    first = paired_summary([0.01, 0.02, 0.03], seed=77, draws=1000)
    assert first == paired_summary([0.01, 0.02, 0.03], seed=77, draws=1000)
    assert first["median"] == 0.02
    assert len(first["median_bootstrap_95pct"]) == 2


def test_serving_analysis_pairs_randomized_blocks_and_queue_counters():
    groups = []
    for block in range(1, 6):
        for condition, request_count, base_ttft, throughput in (
            ("burst4", 4, 0.02, 400.0), ("single", 1, 0.01, 100.0)):
            req = [{"status": "completed", "ttft_s": base_ttft + i * 0.001,
                    "end_to_end_s": base_ttft + 0.04, "inter_chunk_median_s": 0.005,
                    "stream_chunk_count": 5} for i in range(request_count)]
            groups.append({
                "block": block, "condition": condition, "requests": req,
                "throughput_tokens_s": throughput, "requests_s": 10.0,
                "vllm_metrics_before": {
                    "vllm:request_queue_time_seconds_count": [
                        f"vllm:request_queue_time_seconds_count{{engine=\"0\"}} {block}"],
                    "vllm:request_queue_time_seconds_sum": [
                        f"vllm:request_queue_time_seconds_sum{{engine=\"0\"}} {block / 1000}"],
                    "vllm:num_requests_waiting": [
                        "vllm:num_requests_waiting{engine=\"0\"} 0.0"],
                },
                "vllm_metrics_after": {
                    "vllm:request_queue_time_seconds_count": [
                        f"vllm:request_queue_time_seconds_count{{engine=\"0\"}} {block + request_count}"],
                    "vllm:request_queue_time_seconds_sum": [
                        f"vllm:request_queue_time_seconds_sum{{engine=\"0\"}} {(block + request_count) / 1000}"],
                    "vllm:num_requests_waiting": [
                        "vllm:num_requests_waiting{engine=\"0\"} 0.0"],
                },
            })
    summary = analyze({
        "status": "completed", "model": "qwen", "model_revision": "rev",
        "seed": 1, "repetitions": 5, "ready_s": 1.0,
        "gpu_memory_mib_before_server": 0, "gpu_memory_mib_after_server": 1000,
        "server_process_cpu_time_s": 3.0, "server_process_sampled_max_rss_bytes": 10_000,
        "trials": groups,
    }, raw_sha256="raw", manifest_sha256="manifest")
    paired = summary["paired_burst_minus_single"]
    assert paired["median_request_ttft_s"]["median"] == pytest.approx(0.0115)
    assert paired["group_throughput_tokens_s"]["median"] == 300.0
    assert summary["vllm_queue_metrics"]["mean_queue_time_per_request_s_by_group"][
        "burst4"]["median"] == 0.001
