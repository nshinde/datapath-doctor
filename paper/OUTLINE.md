# Datapath Doctor: Evidence-Driven Bottleneck Localization in GPU Data Paths

**Working manuscript outline — not a submission.**

Author: Nilesh Shinde. Independent research.

## Motivation and research questions

Training throughput and inference readiness depend on moving data and weights
through storage, host processing and accelerator memory. Slowdowns can originate
outside the GPU, and downstream idle time alone cannot establish the cause.

- RQ1: Can phase-level measurements and independent system evidence distinguish
  storage, host processing and accelerator transfer bottlenecks in real workloads?
- RQ2: How well do evidence-aware diagnoses work versus timing-only or isolated
  threshold baselines under held-out healthy, single-fault and multi-fault runs?
- RQ3: What are the diagnostic coverage, false-positive rate, detection latency
  and performance overhead, including when the engine should abstain?

## Draft abstract (methods and objectives only)

We investigate lightweight, evidence-driven diagnosis of data movement in GPU
training and model-loading workloads. Datapath Doctor combines input-path
telemetry and rule-based correlation with a reproducible phase-instrumentation
and experiment-evidence framework for checkpoint loading. The existing training
implementation has been evaluated in two controlled A100 scenarios involving
localhost HTTP delay and attached-filesystem contention. The planned inference
evaluation will distinguish storage reads, deserialization and accelerator
transfers, quantify the accuracy and overhead of the resulting diagnoses, and
characterize cases in which measurements are insufficient to identify a cause.
Results for the inference evaluation remain to be collected. No performance
improvement, cross-platform support or production deployment is claimed here.

## Draft system design and methodology (verified implementation only)

Datapath Doctor retains its existing training telemetry and rule interface and
adds a sequential model-loading phase profiler. The profiler records host
operation duration separately from an optional caller-provided completion
wait. The Qwen startup runner now brackets host-to-device transfer, warmup and
first-token work with CUDA stream events and records event duration after an
explicit synchronization. Host wall time, event interval and completion wait
remain separate observations: none alone identifies a physical link or
storage cause. The CogVideoX runner records CUDA-event intervals for device
transfer and generation, plus model-ready and generation-start timestamps.
Qwen readiness is marked after its synchronized warmup; CogVideoX readiness is
marked after pipeline transfer and runtime setup.

Every experiment run has a unique manifest and raw output, records source
revision, public model revision, environment, workload parameters, status and
resource use, and hashes artifacts. Validators check schema, checksums and
selected semantic constraints. Repeated-run analysis reports medians, median
absolute deviations and ranges while retaining failed runs and outliers. The
inference diagnostic prototype fits median/MAD bands from at least five
healthy development observations per metric, marks unavailable signals
explicitly, and requires an elevated phase plus corroborating subsystem
evidence before emitting a root-cause candidate. An unsupported subsystem
causes abstention; a slow lifecycle interval without localization remains a
symptom. The rule prototype has not been evaluated against real fault labels.

On the A100 guest, ext4 task I/O counters and mincore agreed for a dedicated
file after per-file cache advice and a subsequent warm read. On virtiofs,
mincore remained zero and task `read_bytes` remained zero during complete
reads, while `rchar` advanced and no guest block device or available FUSE
tracepoint set was exposed. Accordingly, cache state for attached storage is
unknown. The guest cannot establish host-side virtiofs cache state or physical
remote request latency, so those signals are excluded from causal claims.

The scientific evaluation will use randomized or balanced baseline, fault and
recovery trials, independent subsystem telemetry, and a held-out condition
set. The inference comparison will include phase-timing-only and
independent-threshold baselines. Planned outcomes are precision, recall, F1,
false-positive rate, top-k localization, abstention, detection latency and
paired instrumentation overhead, with uncertainty intervals. No such
diagnostic metrics are reported until intervention trials are authorized,
completed and independently verified.

## Outline

1. Introduction: input starvation and readiness delays; question, hypothesis and
   explicit separation from the prior cross-layer training profiling preprint.
2. Related work: training observability; loading and serving systems; profiling
   and tracing; diagnostic attribution and uncertainty. Establish novelty only
   after a systematic review.
3. Design: existing training rules and correlation; sequential loading profiler;
   manifest/checksum provenance; repeated-phase comparison; planned independent
   hardware evidence and abstention. Distinguish observed phases from causal
   attribution and critical paths.
4. Evaluation methodology: isolated test environment, public workload and exact
   revision, paired or balanced repeated trials, labeled perturbations and
   recovery, instrumentation overhead, timing-only/threshold baselines,
   held-out thresholds and uncertainty.
5. Training results: existing archived data below, then fresh replication.
6. Inference results: to be filled from real evidence after I01 onward.
7. Limitations and threats to validity: nonrepresentative explicit-read loader,
   cache variability, phase overlap, hardware and workload diversity, ground
   truth, instrumentation perturbation, no native NFS/RDMA or production claim
   from the archived data.
8. Reproducibility: repository version, manifests, raw artifacts, analysis scripts,
   environment and workload provenance.
9. Conclusion: restrict claims to measured results.

## Previously recorded training evidence (not newly reproduced)

| Scenario | Baseline samples/s | Fault samples/s | Recovery samples/s |
|---|---:|---:|---:|
| A100 localhost HTTP, 60 ms/read delay | 189.2 | 32.5 | 186.1 |
| A100 attached filesystem, guest-visible virtiofs contention | 185.7 | 67.9 | 186.7 |

Each archived scenario used 20 steps per phase. In each fault phase DPD-001,
DPD-004 and DPD-007 supported a remote input-storage latency verdict. The
baseline and recovery runs are recorded as healthy. These are two individual
scenario demonstrations, not a diagnostic accuracy estimate or a statistical
claim across independent trials.

Sources: experiments/results/a100_http_60ms_2026-09-28.json and
experiments/results/a100_lambda_virtiofs_fio32_2026-09-28.json plus accompanying
fio log. Do not treat virtiofs as proof of NFS or RDMA.

## Initial related-work reading list (not exhaustive)

- Fu et al., ServerlessLLM: Low-Latency Serverless Inference for Large Language
  Models, OSDI 2024. https://www.usenix.org/conference/osdi24/presentation/fu
  Compare optimized checkpoint loading, placement and migration with diagnostic
  evidence rather than claiming a competing serving system.
- NVIDIA, Start and Restore GPU Workloads in Seconds with NVIDIA Snapshot.
  https://developer.nvidia.com/blog/?p=124736
  Consider restore as an alternate loading path, with separate evaluation.
- Nilesh Shinde, Verdicts, Not Traces (arXiv:2612.15542).
  https://arxiv.org/abs/2612.15542
  Clearly distinguish the new data-path and readiness contribution from the
  existing preprint. Do not claim formal peer review of the preprint.

## Publication decision

Do not submit this outline as a paper. Require completed GPU inference trials,
reproducibility artifacts, diagnosis validation with independent labels,
performance/overhead baselines, a related-work review, and author review of
all results and manuscript claims. Do not invent missing results or report
CPU-only tests as GPU performance. Obtain any necessary employment/IP and
publication clearances; no proprietary employer data or resources are used.
