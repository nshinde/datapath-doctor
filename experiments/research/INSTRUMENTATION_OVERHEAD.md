# Inference instrumentation overhead

The startup runner has two workload-identical modes. `instrumented` is the
normal Datapath Doctor measurement path: it samples phase boundaries, reads
process I/O, CPU PSI, per-thread scheduler wait and cgroup memory evidence
around model load, records CUDA events for transfer/warmup/first-token phases,
and reads peak allocated GPU memory. `control` omits those diagnostic
observations. It retains only the common lifecycle wall clocks and the CUDA
synchronization needed to make readiness and token completion comparable.
Both modes load the same local model, tokenize the same prompt, warm up once,
and generate one token.

`run_instrumentation_overhead_cohort.py` randomizes the order of instrumented
and control trials within each paired block, preserves each child's manifest,
raw record and log, and reports median/MAD/range for readiness time,
first-token latency, paired differences and paired percent overhead. Failed
and timed-out trials stay in the summary; incomplete pairs are excluded from
paired distributions and are not silently replaced. Run each process on the
same isolated GPU host, pinned checkpoint, software environment and workload.
The trial timeout is 180 seconds by default. No cache eviction or fault
injection occurs; cache state is recorded as unknown.

This estimates overhead for the measurement bundle in this runner. It does not
measure a production serving daemon, fleet telemetry, or the cost of every
Datapath Doctor collector. Readiness and first-token timing still include
framework and model behavior and should be interpreted as paired differences,
not as a decomposition of individual instrumentation costs.

## Reproduction

```bash
python experiments/research/run_instrumentation_overhead_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model Qwen/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 5 --seed 73026 \
  --budget-authorization "user-authorized A100 inference research" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead
```
