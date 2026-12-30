# Inference diagnostic engine

`datapath_doctor.inference_diagnostics` is an initial baseline-calibrated
correlation layer for aligned inference lifecycle and subsystem measurements.
It returns candidate classifications and includes the measurements that
supported each result. A candidate is not a causal finding: controlled
intervention and recovery labels are needed for scientific validation.

## Evidence model

Each trial supplies lifecycle phase durations and named signals. A signal is
explicitly `observed`, `missing`, or `unsupported`; unsupported telemetry is
never converted to a numeric zero. For an observed signal, callers include its
source and unit. The engine fits a per-metric median and median absolute
deviation (MAD) from at least five independent healthy development trials.
An elevated value is an outlier when it exceeds the baseline median by more
than a generic robust-score multiplier (default 3.5). The multiplier is a
calibration parameter, not a workload-specific latency threshold. Freeze the
development baseline and multiplier before held-out evaluation.

## Current rules

| Phase outlier | Corroborating outlier | Output |
|---|---|---|
| storage read | task storage fetch, I/O PSI, or device await | storage root-cause candidate |
| model load | process `read_bytes` normalized by model-weight bytes | model-weight cache/storage candidate |
| deserialization | process CPU fraction or CPU PSI | CPU deserialization candidate |
| host allocation | memory PSI or allocation stall | memory candidate |
| host-to-device | CUDA event transfer interval or GPU copy utilization | transfer candidate |
| compile | compile-cache miss or compiler work | compile candidate |
| restore | restore I/O wait or task storage fetch | restore candidate |
| device execution | CUDA event interval or GPU utilization | device-execution candidate |
| request queue wait | active requests, queue depth, or timestamp-reconstructed outstanding requests ahead | queueing candidate |

With an elevated phase and observed subsystem signals that remain normal, the
engine reports a symptom with insufficient evidence; missing or unsupported
subsystem signals cause abstention. An elevated subsystem signal without a
matching phase outlier is a contributing factor. Elevated model load, warmup,
first-token, or video-generation latency without localization is reported as a
lifecycle symptom. The current API does not infer causal edges between
multiple simultaneous candidates, expose calibrated probabilities, or replace
the existing training diagnosis interface.

## Limitations and evaluation gate

This is a software design and unit-tested implementation. Held-out queue, CPU,
and memory cohorts have been evaluated; the engine did not outperform
phase-timing or independent-threshold baselines on the small memory cohort.
The Qwen startup runner records task
`/proc/self/io` deltas and system-wide CPU PSI deltas over model load where
available; the standalone queue runner records request queue and CUDA-event
timing. There is no continuous GPU utilization collection or complete
timestamp-aligned telemetry across all subsystems. Do not report
precision, recall, F1, false-positive rate, top-k accuracy, detection latency,
abstention performance, or overhead beyond the evaluated cohorts. Keep rule
development and held-out interventions separate.

The five-block two-client Qwen cohort now records request enqueue, dequeue and
completion times independently of CUDA-event execution. The burst condition
showed one request arriving behind an in-flight request in every block; paired
queue-wait increase was 9.617 ms median while paired CUDA-event change was
0.050 ms median and included zero. The rule accepts
`outstanding_requests_ahead` as independent occupancy evidence, so this known
application-level queue can be localized without attributing the latency to
the GPU. This is rule integration against one controlled queue condition, not
a held-out cross-layer diagnostic evaluation; broad metrics and combined-fault
localization remain outstanding.

The Qwen startup runner records CUDA stream-event intervals for model
transfer, warmup and first-token operations, alongside host wall time and
explicit completion wait. The CogVideoX runner records event intervals for
model transfer and generation. Both capture a model-ready timestamp; Qwen
readiness follows one synchronized warmup, while video readiness follows
pipeline transfer and runtime setup. CUDA events measure the recorded stream
interval; they do not independently prove physical link traffic or explain a
slow transfer. CPU PSI is system-wide and is only an aligned corroborating
signal; it does not attribute pressure to the model process.

In the five-block combined CPU/storage cohort, independent helper telemetry
verified 512 MiB direct reads and CPU consumption in every fault/combined
trial. CPU-only and combined conditions slowed model load, but system-wide
CPU PSI `some` fraction decreased relative to paired baseline. With the five
healthy trials used for development calibration, the current CPU rule returned
symptom/insufficient evidence for all five CPU-only faults; combined faults
produced four symptoms and one trial without a CPU-model-load finding. This is
an observed same-cohort localization miss, not held-out accuracy or an
estimated false-negative rate. Do not feed injected helper CPU time into the
diagnostic feature set; it is independent ground truth for this experiment.

In the first phase-aligned CPU pilot, an independent helper used about 0.983
of one CPU while all five fault model-load phases increased relative to their
paired baselines. System-wide CPU PSI did not increase, and the prototype
returned symptom/insufficient evidence for each fault. This records a
localization miss under the available sensor. It is not a held-out metric or
an estimate of false-negative rate; per-cgroup or per-CPU run-queue evidence
is a candidate for the next calibration.

The 0.5B combined holdout used a separate ten-run no-fault baseline with
model-load median/MAD/range 4.154/0.035/4.072–4.251 s and runnable-wait
2.150/0.138/1.632–2.306. Across the 25 held-out trials, the environment
shifted: baseline-condition medians were 4.338 s and 3.493. Timing-only and
the engine each scored 10 TP/12 FP/3 TN/0 FN; the scheduler-only threshold
scored 10 TP/15 FP/0 TN/0 FN. The engine called CPU a root candidate in four
storage-only and all five recovery trials. This is a held-out false-positive
failure under calibration drift, not evidence of useful overall localization.

The same balanced protocol was repeated for Qwen2.5-7B with a separate
ten-run calibration. Its calibration medians were 11.967 s model load and
14.198 runnable-wait; held-out baseline medians were 15.350 s and 17.873.
Timing-only, the scheduler threshold, and the engine each scored 10 TP/15
FP/0 TN/0 FN, and the engine produced a CPU root candidate for every
condition. Within-block CPU-minus-baseline effects remained consistent on
both model sizes, while the engine did not transport across the measured
host-state shift. These two held-out failures are preserved as primary
results. A drift-aware abstention method must be developed without reusing
these holdouts, then tested on a fresh cohort.

On both models the helper's CPU-time counter verifies treatment delivery, but
system-wide CPU PSI moves downward during CPU contention and does not support
the CPU rule. Per-process scheduler-wait is more responsive within balanced
blocks, but its absolute calibration also drifts. Do not treat aligned high
timing plus an out-of-date absolute scheduler threshold as root-cause evidence.

`assess_calibration` now compares a frozen robust baseline with at least five
independently designated healthy probes. It reports stable, drift,
partial-shift, unsupported, or insufficient evidence. A calibration is marked
drifted when robust outliers occur in both a lifecycle phase and subsystem
signals; any non-stable state causes `diagnose` to abstain with a
`calibration_health` finding. This gate does not infer that an unlabeled
production request is healthy. The evaluator first applied it retrospectively
using the five known baseline-condition trials in the 0.5B and 7B development
holdouts. It then ran unchanged on a fresh 0.5B prospective cohort. All three
cohorts showed phase, CPU PSI, and runnable-wait shift; the gate abstained on
all 25 trials in each, with FPR zero, recall zero, and positive abstention
1.0. The prospective result confirms failure containment but no diagnostic
coverage.

The evaluator also fits a separate contemporaneous baseline using only the
five randomized no-fault trials, then scores the other 20 treatment/recovery
trials. On the fresh 0.5B cohort, contemporaneous phase timing and the evidence
engine both scored 10 TP/0 FP/10 TN/0 FN; the engine added no value. On the
earlier 0.5B holdout, the engine scored 10/0/10/0 and phase timing 10/1/9/0.
On 7B, the engine scored 3/0/10/7 (recall 0.30, F1 0.462, abstention 0.85),
while contemporaneous phase timing scored 10/0/10/0. Thus subsystem
corroboration reduced one false positive in one 0.5B cohort but underperformed
the phase-only baseline on 7B. Calibration from five known controls is an
experimental protocol with real runtime cost, not a free online baseline.

The model-weight cache rule requires both a robust high-outlier `model_load`
phase and a high robust outlier in process `read_bytes` normalized by total
model-weight bytes. Missing or unsupported process I/O remains missing; zero
`mincore` on attached virtiofs is never used as a cold label. The
Qwen2.5-0.5B and 7B controlled local-ext4 cohorts established pre-load
residency independently and measured 988 MB and 15.23 GB of process reads in
cold trials versus zero in warm trials. A separate 0.5B cache holdout used the
five warm trials from the development cohort for calibration and five new cold
plus five new warm trials for evaluation. Phase-timing-only, independent
read-volume threshold, and the engine each scored 5 TP/0 FP/5 TN/0 FN; the
engine had top-1 localization 1.0 and positive abstention 0. Block-bootstrap
intervals were degenerate at these perfect scores. The engine did not improve
over either simpler baseline, and the result does not establish broad
accuracy. The measured cache effect is localized to model-load duration and
does not extend to first-token latency.

### Prospective 7B replication

A subsequent frozen-method prospective 7B replication completed all 25
trials, with ten independently verified CPU and ten storage helper deliveries.
Current-control phase timing scored 10 TP/0 FP/10 TN/0 FN; the evidence engine
scored 9/0/10/1 (F1 0.947, FPR 0, top-1 0.9, abstention 0.55). Block-bootstrap
95% intervals were [0.7, 1.0] for recall and [0.824, 1.0] for F1. The newer
cohort improves on the earlier 7B engine recall of 3/10 but does not surpass
phase timing, which detected all ten injected CPU treatments. The frozen
external calibration still yielded FPR 1.0 for engine and phase timing; the
health gate abstained on every trial. The results preserve the contrast
between a useful within-cohort timing signal and the absence of consistent
incremental value from subsystem corroboration.

The Qwen2.5-7B memory-pressure replication also exposes model-size calibration
drift. Applying the frozen 0.5B memory calibration produced FPR 1.0 for phase
timing, aligned PSI threshold, and engine because all five 7B baseline and
five recovery trials already exceeded the smaller-model bands. Recalibrating
from the five randomized 7B baselines and scoring fault/recovery trials gave
the independent PSI threshold 5/0/5/0, while timing-only and the engine each
gave 4/0/5/1. The conjunction did not improve over the directly aligned PSI
signal. This same-cohort control calibration is not an independent held-out
estimate; it shows that supported subsystem evidence can be more informative
than a conjunction when the large-model phase signal misses a verified fault.

The post-phase decision path was replay-benchmarked on the ten fault/recovery
trials from that 7B cohort, with 5,000 calls per method and telemetry objects
constructed before timing. Per-call median/p95/p99 was 20.22/25.19/31.64
microseconds for the evidence engine, 0.59/0.61/0.66 microseconds for phase
timing, and 0.20/0.21/0.23 microseconds for the independent PSI threshold.
The engine's ten per-trial medians had a block-bootstrap 95% interval of
19.87–24.83 microseconds. This is rule computation after phase completion;
fault-onset-to-alert latency, collection, serialization and serving integration
remain unmeasured. The result does not convert offline evaluation into a live
latency claim.

## Exact-context rolling healthy calibration

`datapath_doctor.inference_calibration.WorkloadCalibrationBank` adds a
workload-aware profile manager without changing the training APIs or the
existing `diagnose` entry point. A profile key hashes the model ID and pinned
revision, dtype, workload kind and signature, host signature, and software
signature. It uses no cross-context fallback: a changed model, prompt/batch
shape signature, GPU/NUMA signature, driver, or runtime needs a separately
attested healthy calibration set. This intentionally trades coverage for
avoiding unsupported transport assumptions.

Only `VerifiedHealthyProbe` records can update a profile. The caller must
provide an independent healthy-probe evidence source and reference; diagnostic
predictions and fault labels are not inputs to this API. Within each exact
context, probe sequence numbers and timestamps must increase, duplicate IDs
are rejected, and observations are never backdated. The profile is withheld
until at least five probes yield a band and is refit over a bounded rolling
window using the same generic median/MAD estimator. A configurable age limit
causes diagnosis to abstain when a profile is missing, stale, or timestamped
in the future. Runtime diagnosis does not update calibration.

The manager now has a chronological randomized evaluation. For each 25-trial
held-out cohort (five baseline, CPU, storage, combined, and recovery blocks),
the evaluator diagnosed each observation before admitting an independently
attested healthy baseline. No fault labels or future observations enter the
profile. All tested methods had zero abstention and full decision coverage.
CPU-fault recall/F1 for the online engine were 0.4/0.571 on Qwen2.5-0.5B and
0.5/0.667 on 7B; five-block bootstrap intervals were [0.1, 0.8]/[0.182,
0.889] and [0.2, 0.8]/[0.333, 0.889], respectively. On 0.5B it underperformed
the development-frozen scheduler threshold (recall 0.9, F1 0.947); on 7B it
underperformed phase timing (recall 1.0, F1 0.952). It therefore has no
demonstrated consistent incremental localization value. Verified storage
helper delivery did not produce a model-load effect distinguishable from zero
in either five-block cohort. The results are narrow single-guest evidence;
healthy-attestation cost, context-cardinality behavior, drift response, and
broader fault populations remain open. Full per-method results and artifact
locations are recorded in `PROGRESS.md` and the manuscript.
