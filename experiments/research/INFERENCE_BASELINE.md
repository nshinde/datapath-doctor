# Current-instance no-fault inference baseline

This runner collects independent healthy startup measurements before a
separate held-out experiment. It launches fresh public Qwen2.5-0.5B processes
under the same two-CPU affinity used by the combined CPU/storage study. Each
trial is limited to 120 seconds. No helper contention, cache eviction, or
system-wide setting is used. It records model-load duration, process runnable
wait, system CPU PSI, process read counters, readiness time, child manifest,
and logs. Failed runs remain in the cohort.

Ten no-fault processes are the proposed development sample for the next
combined study. Only these measurements and the existing rule-development
cohort are available for calibration; the held-out treatment results must not
be used to tune the rule.

## A100 result

Ten of ten fixed-affinity trials completed for pinned Qwen2.5-0.5B. Model-load
median/MAD/range was 4.154/0.035/4.072–4.251 s. System CPU PSI fraction was
0.1251/0.0007/0.1210–0.1280, and process runnable-wait fraction was
2.150/0.138/1.632–2.306. All ten child manifests validated and all trial-log
hashes matched. Cohort `2e13d1874aa444beb9b24b81e6b932c7` summary SHA-256 is
`a8779bb2d1e0680c6047c86c8ee06d69c47a78dd598cba3a2224d86c5304cb8d` at
`/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/inference-baseline/2e13d1874aa444beb9b24b81e6b932c7/`.
The A100 reported 0% GPU utilization and 0 MiB allocated after completion.

```bash
python experiments/research/run_inference_baseline_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model Qwen/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 10 --target-cpus 0 1 \
  --budget-authorization "user-authorized A100 inference research" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/inference-baseline
```
