# Bounded inference queue experiment

`run_inference_queue_cohort.py` uses Qwen2.5-0.5B as a single loaded model
behind one process-local FIFO worker and two client threads. Within each
randomized block, baseline and recovery arrivals are separated by 300 ms;
burst arrivals start from a barrier. The workload holds GPU count, prompt,
decoding and worker count constant. This measures application queueing; it is
not a production serving scheduler or a storage/CPU/memory fault.

For each request the runner records enqueue, dequeue and completion-derived
queue wait, service wall time and end-to-end latency. CUDA events bracket the
one-token forward/generation interval and completion is synchronized before
recording it. Report device execution separately from host queue and completion
times. The manifest stores the prompt character count and SHA-256, not the
prompt text. `outstanding_requests_ahead_at_enqueue` is reconstructed from enqueue
and completion timestamps; it counts accepted earlier requests that had not
completed when the request arrived. Each request must return one token. Five
blocks produce 30 requests and
preserve individual trial records plus a cohort raw file. Failed trials remain
in the run directory.

## A100 result

The corrected five-block run `daab2e1e7b3a474db33b5adbb96d1f3d` completed all
15 trials and 30 one-token requests. Baseline queue-wait median/MAD/range was
77/11/37–93 microseconds; burst was 9.604/9.563/0.037–20.084 milliseconds;
recovery was 71/15/39–120 microseconds. The burst's end-to-end latency was
29.104/9.493/19.256–38.991 ms, while service wall time (19.190/0.271/
18.802–20.205 ms) and CUDA event interval (19.111/0.224/18.746–20.036 ms)
remained similar to baseline. Every burst block had exactly one request
arriving while an earlier request remained in flight; baseline and recovery
had no overlap. This is direct evidence of application FIFO queue delay. It
does not indicate GPU saturation: the CUDA execution interval stayed stable.

The raw artifact SHA-256 is
`8f7d103fc0179e1966ca01fe4aa2e3a6af07b0cb5ce20c695f6e0e10f5be3586`.
`datapath_doctor.inference_queue_analysis` validates the manifest, hashes and
balanced block labels, then reports condition distributions and paired
block-level differences. Across the five paired block medians, burst-minus-
baseline queue wait was +9.617 ms (MAD 0.087 ms, range +9.531–+9.984 ms).
Burst-minus-baseline CUDA event difference was +0.050 ms (MAD 0.039 ms,
range -0.233–+0.155 ms). Recovery-minus-baseline queue wait was +0.003 ms
(MAD 0.011 ms, range -0.017–+0.022 ms). The analysis JSON SHA-256 is
`4071f84e3ce95e5d68d7382736e6ba0d7f666691196e4fcd77e8619286f05d3e`.

The initial queue launch failed before trials because
of a stale synchronization reference; that failed run is preserved. An early
full run collected all requests but used a racy queue-depth field, so its raw
data is retained but excluded from the primary queue-overlap result. The
primary result uses enqueue/completion overlap reconstructed from timestamps.

The same five-block protocol completed on pinned Qwen2.5-7B after copying its
34-file, 15 GiB model tree from persistent storage to guest ext4 and matching
every file SHA-256. The primary 7B run is
`18e2ea71db6347deaa350e49a6ef6672` (30 requests). Baseline/burst/recovery
queue-wait medians/MADs/ranges were 0.051/0.021/0.029–0.105 ms,
11.646/11.601/0.044–24.002 ms, and 0.073/0.015/0.029–0.115 ms. Paired
burst-minus-baseline queue wait was +11.853 ms (MAD 0.116 ms, range
+11.572–+11.970 ms); paired CUDA-event difference was +0.138 ms (MAD
0.066 ms, range -0.254–+2.214 ms), including zero. The CUDA range preserves
one slower event interval and does not rule out incidental device variation.
The analysis JSON SHA-256 is
`aa341f2885848fbe7c9b9d0db494845a168d4ee0f1b0d03482ebab3d7dbb9636`.

The only treatment is two simultaneous arrivals to the single FIFO worker.
Isolation is one model process, one GPU worker, two client threads and a queue
capacity of two. Processes exit after the cohort; no system or cgroup settings
change. A 300 ms spacing condition is an application-level control whose
no-queue behavior must be verified from observed queue waits in the results.

Example on the A100:

```bash
PYTHONPATH=src /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  experiments/research/run_inference_queue_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 5 --seed 9721 \
  --budget-authorization "user-authorized bounded inference queue experiment" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/inference-queue
```

Do not claim diagnostic accuracy from this workload alone. The arrival schedule
defines a known application queue condition. It does not independently
establish hardware saturation or identify a GPU/storage root cause.

## Held-out queue diagnostic evaluation

Queue-rule development uses the 0.5B run above. Held-out evaluation uses a
separate five-block run at
`runs/inference-queue-heldout/1d8db231235c47598d33c8a6baf18708/`, with a
different prompt fingerprint and block seed. The model revision and inference
protocol remain fixed. The held-out cohort was collected after the queue rule
and comparison methods were selected. The evaluator calibrates its robust
queue-wait and occupancy bands only from the ten development baseline requests.

`datapath_doctor.inference_queue_evaluation` compares three request-level
alerts: the calibrated timing-only phase band, a development-baseline p95 wait
threshold paired with an independently calibrated occupancy outlier, and the
cross-layer evidence engine's queue root-cause candidate. Ground truth is an
observed later request enqueued while an earlier request remains in flight
during the controlled burst. It is not a claim about the physical GPU being
the cause. Precision, recall, F1 and false-positive rate are accompanied by
95% percentile intervals from a block bootstrap that resamples the five
independent blocks and retains their within-block request dependence. The
queue-wait value of correctly detected positive requests is reported as an
observable latency proxy; it is not onset-to-alert time.

This held-out evaluation has only five positive burst-overlap requests, all
from one model, one A100 guest and one FIFO implementation. Its intervals and
scope must be shown with any metric. It cannot establish performance for other
schedulers, workloads, fault categories or hardware. Queue-rule accuracy is
reported separately from the combined CPU/storage results, which exposed an
observed CPU localization miss. Paired instrumentation overhead is still
unmeasured.

On the held-out set, timing-only detected all five positives and raised one
false positive among 25 negatives (precision 0.833, recall 1.0, F1 0.909, FPR
0.040). The independent threshold comparator and evidence engine each returned
5 TP, 0 FP, 25 TN and 0 FN (precision, recall, F1 and top-1 queue localization
all 1.0; FPR and positive-case root-cause abstention 0). The correctly detected
positive queue-wait proxy had median/MAD/range 18.904/0.125/18.721–20.493 ms.
The five-block percentile bootstrap is degenerate at [1.0, 1.0] for the two
perfect methods because no sampled block changes their classification; that
interval must not be read as high precision of the estimate. Timing-only F1's
interval was 0.769–1.0, with FPR 0–0.12. The comparison shows this simple
threshold baseline matches the evidence engine on this narrow task; it does
not establish incremental diagnostic value. Evaluation JSON SHA-256 is
`feeb9151d83b27c8e72f9b81fa0a315068fa43a9d293f7a587dc97cdde6408fc`; its
manifest and every referenced artifact validate.

The evaluator was then repeated on Qwen2.5-7B, calibrated from its separate
five-block 7B development run `18e2ea71db6347deaa350e49a6ef6672`. The held-out
cohort `f42afcdfeb454b32b6a9bec6b6538f76` used a distinct prompt fingerprint
and seed, completed 15 trials and 30 requests, and verified one burst overlap
in each block. Paired burst-minus-baseline queue wait was +12.112 ms median
(MAD 0.275 ms, range +11.810–+14.523 ms); paired CUDA-event execution
difference was +0.113 ms (MAD 0.233 ms, range -0.232–+2.604 ms). Recovery
queue wait returned near baseline (paired median -0.006 ms, MAD 0.010 ms,
range -0.016–+0.011 ms). Timing-only, independent threshold and evidence
engine each produced 5 TP, 0 FP, 25 TN and 0 FN, with no positive-case engine
abstention and top-1 queue localization 5/5. Their bootstrap intervals are
again degenerate because all five blocks agree. This is a second narrow
workload-specific result, not evidence that the evidence engine adds value
over the simple threshold or generalizes across serving systems. Raw,
evaluation, and paired-analysis SHA-256 values are respectively
`28c3c8d30ba9eb3dac1b7b249281e90ed349792003e66680d7d84a0a01c5a19e`,
`a171d9b36bcbe2ee7e7ae69e524df216294d234491291d86e212d8d9003765a1`, and
`59e8fd5a5ac0779826614e72be43ea03b6938e307377a41dafaee33488615bb1`.
All three analysis/raw artifacts are registered and validated in the run
manifest.
