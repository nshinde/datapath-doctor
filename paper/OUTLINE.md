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

## Draft abstract (preliminary evidence)

We investigate lightweight, evidence-driven diagnosis of data movement in GPU
training, model startup and inference workloads. Datapath Doctor combines
input-path telemetry and rule-based correlation with phase instrumentation,
independent subsystem evidence, and explicit abstention when telemetry is
unavailable. On one virtualized A100 guest, a controlled single-worker queue
experiment with public Qwen2.5-0.5B and Qwen2.5-7B models added 9.617 ms and
11.853 ms median paired queue wait under two-client bursts, respectively;
CUDA-event execution remained similar to baseline. Three CogVideoX-2B runs
completed with generation intervals near 84.85 s, while readiness and transfer
intervals varied widely under unknown attached-cache conditions. Verified
local-ext4 contention showed no consistent 0.5B startup effect and a small
paired 7B increase; a 4 GiB allocation created no memory pressure. In
combined CPU/storage trials, CPU contention increased model-load time on both
model sizes, but system-wide CPU PSI moved opposite to the treatment. Two
cross-time held-out comparisons exposed baseline drift: the current engine
matched timing-only at FPR 0.80 on 0.5B and at FPR 1.0 on 7B. These results
establish controlled measurement and one application-queue localization case,
not general diagnostic accuracy. A calibration-health gate cut FPR to zero in
retrospective analysis by abstaining on every trial, including all injected
CPU trials; positive coverage was zero. It contains unsupported diagnoses but
does not yet provide useful coverage. With five randomized current baselines,
the fresh 0.5B cohort gave the timing-only and evidence-engine rules 10 TP,
0 FP, 10 TN, and 0 FN; the engine showed no incremental value. On 7B,
contemporaneous phase timing was perfect on 20 treatment/recovery trials while
the evidence engine recalled only three of ten CPU trials. The control-based
approach costs five healthy startup probes and does not yet establish a
practical online policy.
  A frozen-method prospective 7B replication improved engine recall to 9/10
  (F1 0.947, FPR 0), but phase timing remained 10/10 (F1 1.0, FPR 0); the
  engine therefore still has no demonstrated incremental benefit. Its
  five-block bootstrap intervals were broad (recall 0.7–1.0; F1 0.824–1.0).
  Separate five-positive held-out queue cohorts for
  Qwen2.5-0.5B and Qwen2.5-7B, the evidence engine and independent threshold
  comparator detected all positives without false positives; timing-only made
  one false positive on 0.5B and none on 7B. Threshold performance matched the
  evidence engine. In a separate held-out CPU cohort, per-process scheduler
  wait let the evidence engine detect all five injected faults with no
  root-cause false positives among ten baseline/recovery trials; timing-only
  made two false positives and an independent dual-threshold baseline made
  one. Development localization was four of five. These small cohorts do not
  establish broad generalization. A five-block Qwen2.5-0.5B memory-pressure
  holdout verifies a 5 GiB resident helper allocation and phase-local kernel
  memory.high events. Timing-only, independent PSI threshold and the engine
  each score 5 TP/0 FP/10 TN/0 FN; perfect-score bootstrap intervals are
  degenerate, and the engine shows no incremental advantage. The 7B replication
  had frozen 0.5B-calibrated FPR 1.0 for all methods; five current 7B controls
  then yielded 5/5 recall for PSI-only and 4/5 for timing and the engine, each
  with zero false positives. A five-pair
  startup-runner ablation measured median paired readiness
  overhead of 8.75% (range -1.23–24.53%) and first-token overhead of 1.41%
  (range -14.21–2.30%); cache state remained unknown and the spread prevents a
  stable-cost claim. A five-pair 7B replication measured +6.28% readiness and
  +0.69% first-token median overhead, with bootstrap intervals spanning zero
  (-14.90–+12.72% and -3.15–+3.10%). Full diagnostic-engine overhead remains unmeasured. On a
  three-block
  Qwen2.5-0.5B TorchInductor cache experiment, first-call median fell from
  24.381 s cold to 11.303 s warm, with all 195 cached files reused by hash;
  steady CUDA-event forward medians were 7.859 ms cold and 8.180 ms warm,
  versus 17.880 ms uncompiled. This is one forward on one A100, not serving
  throughput. A matched three-block Qwen2.5-7B cohort measured 26.908 s cold
  and 12.357 s warm first-call medians (paired ratio 2.182); warm trials reused
  194 cache files. Steady CUDA-event medians were 14.580 ms cold and 16.119 ms
  warm versus 21.808 ms uncompiled. This second model supports a narrow
  compile-cache replication, still on one guest and not an end-to-end serving
  result.

  A separate five-pair local-ext4 model-weight cache cohort established the
  state immediately before deserialization with per-file mincore checks. Cold
  trials were 0% resident before and 100% resident after load; warm trials
  were 100% resident before and after. Process `read_bytes` during model load
  was 988,098,560 B cold and 0 B warm. Paired model-load time was +0.553 s
  cold (MAD 0.056 s, range +0.497–+0.833 s). Readiness differences ranged
  -0.527–+3.890 s and first-token differences -0.889–+0.435 ms, so cache
  localization is supported for model-load time only. A second five-pair
  Qwen2.5-7B cohort verified 0% cold and 100% warm pre-load residency across
  all four shards; cold model loads read 15.23 GB versus zero bytes warm.
  Paired cold-minus-warm model-load time was +4.333 s (MAD 0.193 s,
  range +4.126–+4.631 s). First-token paired differences spanned
  -0.735–+0.732 ms. The result generalizes the cache-localized model-load
  shift to 7B on this guest, while first-token latency remains overlapping.

  For the 0.5B cache diagnostic holdout, five warm development trials froze a
  model-load median of 3.714 s and MAD of 0.033 s. The five-cold/five-warm
  holdout scored 5 TP/0 FP/5 TN/0 FN for timing-only, an independent normalized
  read threshold, and the evidence engine. Engine top-1 localization was 1.0
  with zero positive abstentions. The block-bootstrap intervals are degenerate
  and the engine matched both simpler baselines, so no incremental value is
  claimed.

| Held-out method | TP | FP | TN | FN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase timing only | 5 | 0 | 10 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |
| Independent PSI threshold | 5 | 0 | 10 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |
| Evidence engine | 5 | 0 | 10 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |

Compile-cache first-call medians are 24.381 s cold and 11.303 s warm across
three paired blocks (MAD 0.174 s and 0.021 s; ranges 24.083–24.555 s and
11.282–11.354 s). Warm processes reused all 195 cache files by SHA-256 and
created no new files. The first call includes compile/cache host work, while
CUDA-event values describe a later steady forward.

Qwen2.5-7B first-call medians were 26.908 s cold and 12.357 s warm across
three paired blocks (MAD 0.116 s and 0.001 s; ranges 26.792–27.051 s and
12.333–12.359 s). Paired cold-minus-warm was 14.575 s (MAD 0.119 s,
range 14.433–14.694 s), and paired ratio was 2.182 (MAD 0.007,
range 2.168–2.189). Warm processes reused all 194 cached files. Baseline,
cold and warm CUDA-event steady-forward medians were 21.808, 14.580 and
16.119 ms. The cohorts are three blocks per model on a single guest; the
results do not establish serving throughput or model-population generality.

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
symptom. The queueing rule accepts timestamp-reconstructed outstanding
requests as occupancy evidence. It has been exercised against a controlled
application-queue condition, but the other subsystem rules and overall
diagnostic accuracy remain unevaluated against broad held-out fault labels.
The memory-pressure rule requires an elevated model-load phase and aligned
cgroup memory PSI. Fault labels are independently verified by helper RSS and
kernel memory.high events during model loading. In a held-out cohort of five
positive and ten healthy baseline/recovery trials, all three comparisons
match; this evaluates the rule but does not show an advantage over timing-only
or a simple PSI threshold.

On the A100 guest, ext4 task I/O counters and mincore agreed for a dedicated
file after per-file cache advice and a subsequent warm read. On virtiofs,
mincore remained zero and task `read_bytes` remained zero during complete
reads, while `rchar` advanced and no guest block device or available FUSE
tracepoint set was exposed. Accordingly, cache state for attached storage is
unknown. The guest cannot establish host-side virtiofs cache state or physical
remote request latency, so those signals are excluded from causal claims.

Completed cohorts use balanced baseline, fault/burst and recovery blocks where
appropriate, with independent evidence such as helper process I/O, device
sectors, memory PSI/events, request enqueue/completion timestamps and CUDA
events. The queue analysis reports paired block differences and full ranges.
The memory-pressure cohort synchronizes the target at the model-load boundary,
waits for independently verified helper RSS, then samples cgroup PSI and
memory.high event counters across model loading. Memory limits are isolated to
a temporary user-systemd cgroup; no base session or host-wide controls change.
For a queue-only held-out comparison, the 0.5B development run calibrates
robust phase and occupancy bands; a separate five-block run uses a distinct
prompt fingerprint and seed. The evaluator compares timing-only, an
independent wait-plus-occupancy threshold, and the evidence engine, reporting
request-level precision, recall, F1, FPR, top-1 queue localization, abstention,
and block-bootstrap intervals. The queue-only metrics do not establish overall
diagnostic accuracy: the held-out set has five positives, one model, one guest,
and one application FIFO, and a simple independent threshold matches the
engine. Broader fault categories and model/serving generalization remain to be
evaluated; full online diagnostic-engine overhead and detection latency remain
unmeasured.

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
6. Inference results: queue localization on 0.5B and 7B, held-out queue metrics
   with narrow scope, storage and memory negative/unsupported evidence, and
   repeated video feasibility.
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

## Related-work check (initial, not exhaustive)

- Xu et al., TELLER: Non-intrusive Cross-Layer Root-Cause Analysis for LLM
  Inference, ASE 2026, DOI 10.1145/3832783.3837440.
  https://conf.researchr.org/details/ase-2026/ase-2026-research-track/144/TELLER-Non-intrusive-Cross-Layer-Root-Cause-Analysis-for-LLM-Inference
  This is direct and close prior work: it correlates NVTX/CUPTI traces and
  service logs, reconstructs per-request structure, and evaluates cross-layer
  inference diagnosis on multi-node workloads. Datapath Doctor cannot claim
  novelty for cross-layer inference RCA in general. A candidate distinction is
  controlled, independently verified localization of model startup and
  infrastructure data-movement bottlenecks, including unsupported guest
  telemetry and abstention. That distinction needs a careful paper-level
  comparison and held-out intervention results before it can be claimed.
- Fu et al., ServerlessLLM: Low-Latency Serverless Inference for Large Language
  Models, OSDI 2024, pp. 135–153.
  https://www.usenix.org/conference/osdi24/presentation/fu
  This optimizes tiered loading, migration and model placement. Treat it as an
  adjacent system objective, not a diagnostic baseline.
- Dayan, Neria and Karabulut, Reducing Cold Start Latency for LLM Inference
  with NVIDIA Run:ai Model Streamer, NVIDIA Technical Blog, 2025.
  https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer/
  This optimizes parallel storage reads and direct weight streaming. Its
  reported phase and readiness measurements are relevant methodology context.
- Kahn et al., Start and Restore GPU Workloads in Seconds with NVIDIA Snapshot,
  NVIDIA Technical Blog, 2026.
  https://developer.nvidia.com/blog/start-and-restore-gpu-workloads-in-seconds-with-nvidia-snapshot/
  This checkpoints and restores initialized CPU/GPU state. Snapshot restore is
  a separate path and should not be folded into ordinary model-load timing.
- Nilesh Shinde, Verdicts, Not Traces (arXiv:2612.15542).
  https://arxiv.org/abs/2612.15542
  Clearly distinguish the new data-path and readiness contribution from the
  existing preprint. Do not claim formal peer review of the preprint.

## Publication decision

## New 2026-12-30 results to incorporate

- Exact-context chronological calibration was evaluated on independent
  randomized five-block cohorts for Qwen2.5-0.5B and 7B. The online engine
  scored CPU-fault F1 0.571 and 0.667, respectively. It was worse than the
  development-frozen scheduler threshold on 0.5B and worse than phase timing
  on 7B. Storage helper delivery was verified, but storage-only paired
  model-load intervals overlapped zero for both sizes. Preserve this negative
  result and do not frame adaptive calibration as an accuracy improvement.
- vLLM 0.9.2 localhost serving cohorts completed 25/25 requests on each model.
  Four-request bursts increased median TTFT by +6.382 ms on 0.5B and
  +15.859 ms on 7B in paired blocks, with corresponding throughput increases.
  The waiting-request gauge was sampled only at group boundaries, stayed zero,
  and did not independently corroborate transient queue buildup. This is a
  short serving-load characterization, not a validated queue diagnosis.
- Full-system instrumentation overhead, onset-to-alert latency, repeated
  CogVideoX evaluation, held-out calibration drift, LaTeX compilation/PDF
  inspection, and broader intervention categories remain open. The A100
  regression suite now passes 251 tests; the local suite passes 249 with two
  optional skips. Raw runs and checksums remain on the persistent filesystem.

Do not submit this outline as a paper. Require completed GPU inference trials,
reproducibility artifacts, diagnosis validation with independent labels,
performance/overhead baselines, a related-work review, and author review of
all results and manuscript claims. Do not invent missing results or report
CPU-only tests as GPU performance. Obtain any necessary employment/IP and
publication clearances; no proprietary employer data or resources are used.
