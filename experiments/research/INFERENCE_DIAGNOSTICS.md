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

For the combined CPU/storage held-out study, a separate no-fault baseline
runner collected model-load time, process runnable wait, system CPU PSI, and
process read counters on ten fresh Qwen startup processes pinned to the same
two CPUs. Model-load median/MAD/range was 4.154/0.035/4.072–4.251 s;
runnable-wait fraction was 2.150/0.138/1.632–2.306. This current-instance
baseline freezes the phase and scheduler-wait bands before the proposed
combined treatment. The 25-trial combined holdout has not been authorized or
run.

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
