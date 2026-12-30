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

```bash
python experiments/research/run_inference_baseline_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model Qwen/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 10 --target-cpus 0 1 \
  --budget-authorization "user-authorized A100 inference research" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/inference-baseline
```
