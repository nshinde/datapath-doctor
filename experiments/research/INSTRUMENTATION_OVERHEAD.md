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

## A100 result

Five paired blocks completed all ten runs for Qwen2.5-0.5B revision
`060db6499f32faf8b98477b0a26969ef7d8b9987` on the A100 guest. Order was
seeded and randomized within each pair. Cache condition remained unknown.
Median (MAD, range) readiness elapsed time was 14.301 (1.061,
13.214–16.480) s instrumented and 13.323 (0.056, 13.150–13.379) s control.
Paired instrumented-minus-control readiness was +1.150 s (MAD 1.256,
range -0.165–+3.246 s), or +8.75% median paired overhead (MAD 9.54,
range -1.23–+24.53%). The spread and cache uncertainty prevent a precise
cost attribution.

First-token latency was 19.901 ms (MAD 0.177, range 19.515–20.268 ms)
instrumented and 19.583 ms (MAD 0.133, range 19.450–23.624 ms) control.
Paired difference was +0.274 ms (MAD 0.177, range -3.356–+0.451 ms), or
+1.41% median paired overhead (MAD 0.89, range -14.21–+2.30%). The negative
minimum is driven by one slower control trial; all five block deltas are
retained below. These five pairs are too few to claim a stable percent cost.

| Block | Readiness delta (s) | First-token delta (ms) |
|---:|---:|---:|
| 1 | +3.2465 | -3.3562 |
| 2 | -0.1650 | -0.2323 |
| 3 | +1.1758 | +0.3184 |
| 4 | -0.1058 | +0.4508 |
| 5 | +1.1500 | +0.2742 |

The complete cohort has ten schema-valid child manifests and matching log
hashes. Its summary SHA-256 is
`cb302792648b3023611ae590ad06a2fd2e2c9972ee8cd13e797e53ed17906d61`; raw
records and logs are under
`/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead/39bf710405b149d8a439f2938f9f3992/`.
This measures the startup runner's instrumentation bundle only. It does not
measure full online diagnostic-engine overhead or detection latency.

## Qwen2.5-7B A100 result

Five randomized instrumented/control pairs completed on pinned Qwen2.5-7B
revision `d149729398750b98c0af14eb82c78cfe92750796`. All ten child manifests
and their referenced artifacts validated, and all trial-log hashes matched.
Cache state remained unknown. Model-ready elapsed time was 16.779 s (MAD
0.345, range 16.434–20.144) in control and 17.832 s (MAD 0.690, range
16.885–18.524) with instrumentation. Paired instrumented-minus-control was
+1.053 s (MAD 1.037, range -3.002–+2.090), or +6.28% median paired overhead
(MAD 6.44 percentage points, range -14.90–+12.72%). The paired median's
block-bootstrap 95% interval was -3.002–+2.090 s (-14.90–+12.72%).

First-token latency was 23.749 ms (MAD 0.272, range 23.477–24.754) in control
and 23.913 ms (MAD 0.157, range 23.562–24.226) with instrumentation. Paired
difference was +0.164 ms (MAD 0.566, range -0.780–+0.729), or +0.69% median
paired overhead (MAD 2.41 percentage points, range -3.15–+3.10%). The
block-bootstrap 95% interval was -0.780–+0.729 ms (-3.15–+3.10%). With five
pairs, both intervals span zero and remain too wide for a precise cost claim.
This tests the startup measurement bundle only, not the complete serving
diagnostic engine.

The 7B paired workload can be reproduced with:

```bash
PYTHONPATH=src python experiments/research/run_instrumentation_overhead_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-7B \
  --model Qwen/Qwen2.5-7B \
  --model-revision d149729398750b98c0af14eb82c78cfe92750796 \
  --repetitions 5 --seed 73027 --trial-timeout-s 180 \
  --budget-authorization "user-authorized paired 7B instrumentation overhead evaluation" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead-7b
```

The deterministic analysis is generated from the cohort summary with:

```bash
PYTHONPATH=src python experiments/research/analyze_instrumentation_overhead.py \
  --summary /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead-7b/a63aff2a55114b7e9151e1fc92c658e2/cohort-summary.json \
  --output /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead-7b/a63aff2a55114b7e9151e1fc92c658e2/paired-analysis.json
```

The cohort summary SHA-256 is
`62d2b2d2bd9a14f3b93d382348f0b62653500f0951bbf1309b99c9f425fa531a`; paired
analysis SHA-256 is
`1cb51d253675ebaf507e8741b9ec3ac4ae10e41415b0ae0081fcb885f8f9650e`. Both
have matching sidecars on the persistent filesystem.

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
