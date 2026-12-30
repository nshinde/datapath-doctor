# datapath-doctor

**datapath-doctor** is an evidence-based diagnostic engine for the **storage and
data-loading input path of ML training jobs**.

It answers a question that GPU utilization alone cannot:

> **Why is the training loop waiting for data?**

The tool combines DataLoader timing, worker behavior, prefetch state, Linux I/O
pressure, block-device telemetry, storage identity, checkpoint timing, and
optional remote-storage signals. Ten independent rules detect specific failure
signatures, and a correlation layer combines their evidence into a likely root
cause, contributing factor, or diagnostic symptom.

datapath-doctor is part of a broader open-source ML infrastructure observability
toolkit alongside [torchguard](https://github.com/nshinde/torchguard),
[stallscope](https://github.com/nshinde/stallscope), and
[nccl-doctor](https://github.com/nshinde/nccl-doctor).

Where nccl-doctor asks **"why is collective communication slow?"**,
datapath-doctor focuses one layer earlier:

**"Why is the accelerator waiting for its next batch?"**

## Why this exists

`nvidia-smi` can show GPU utilization dropping between steps, but it cannot tell
you whether the cause is:

- saturated local storage
- latency on network-backed storage
- CPU-bound decode/tokenization/augmentation
- an empty DataLoader prefetch queue
- a small-file-heavy dataset layout
- system-wide I/O contention
- shuffle-buffer stalls
- synchronous checkpoint writes
- crashing/restarting DataLoader workers

Compute-centric profilers see the accelerator side well. datapath-doctor is
built from the opposite direction: instrument the input path, detect independent
signals, then correlate those signals into a more useful diagnosis.

## How it works

```text
Training loop
     |
     v
DataLoaderProfiler + system/storage collectors
     |
     v
StepSample telemetry
     |
     v
WindowSummary
     |
     v
10 independent diagnostic rules
     |
     v
Findings + evidence
     |
     v
Correlation engine
     |
     +--> likely root cause
     +--> contributing factor
     +--> diagnostic symptom
```

The rules intentionally stay independent and unit-testable. Correlation happens
after rule evaluation, using the measurements stored in each finding's
`evidence` rather than treating the presence of a rule ID alone as proof.

For example:

```text
training waits on input for 55% of step time
        |
        v
prefetch queue near-empty in 80% of samples
        |
        v
network-backed storage latency = 65 ms
        |
        v
LIKELY ROOT CAUSE
remote input-storage latency is starving the training loop
Confidence: high
```

The correlation layer also prefers a more specific causal signature over a
generic downstream symptom. For example, tiny reads at very high IOPS can be
reported as **small-file I/O overhead** even when the disk is also highly
utilized, rather than stopping at the less-specific diagnosis of disk
saturation.

## Install

```bash
pip install datapath-doctor
```

Optional extras:

```bash
pip install "datapath-doctor[torch]"
pip install "datapath-doctor[remote]"
```

For development:

```bash
git clone https://github.com/nshinde/datapath-doctor.git
cd datapath-doctor
pip install -e ".[dev]"
```

## Quickstart

No GPU or real training job is required to exercise the diagnostic engine.
Six synthetic fault scenarios are included:

```bash
datapath-doctor demo --scenario healthy
datapath-doctor demo --scenario network_fs_latency
datapath-doctor demo --scenario cpu_bound_decode
datapath-doctor demo --scenario small_file_storm
datapath-doctor demo --scenario checkpoint_stall
datapath-doctor demo --scenario worker_crash_loop

datapath-doctor rules
datapath-doctor runs
datapath-doctor trends
```

## Real A100 validation

A controlled input-path fault-injection run was executed on an
**NVIDIA A100-SXM4-40GB** using datapath-doctor 0.2.0, PyTorch 2.7.0, and
CUDA 12.8. The same CUDA training-style workload ran through three phases:
baseline, a 60 ms/read injected HTTP storage delay, and recovery.

| Phase | Throughput | Data wait | Remote read latency | Prefetch depth | GPU util | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| Baseline | 189.2 samples/s | 0.36% | 0.92 ms | 4.0 | 59.0% | none |
| 60 ms fault | 32.5 samples/s | 87.34% | 61.26 ms | 0.0 | 14.4% | remote input-storage latency |
| Recovery | 186.1 samples/s | 0.37% | 0.92 ms | 4.0 | 59.5% | none |

Under the injected fault, throughput fell by **82.8%**, GPU utilization fell by
**75.6%**, and datapath-doctor produced a **high-confidence root-cause**
diagnosis supported by DPD-001, DPD-004, and DPD-007:

```text
60 ms/read injected latency
        |
        v
remote read latency = 61.3 ms
        |
        v
prefetch queue depth = 0
        |
        v
training waits on input for 87.3% of step time
        |
        v
LIKELY ROOT CAUSE
remote input-storage latency is starving the training loop
```

After removing the fault, throughput returned to within **1.7% of baseline**
and the input path was again reported healthy.

This experiment uses a controlled **localhost HTTP/socket-backed input path**.
It validates the diagnosis on a real A100 training loop, but it is **not**
presented as NFS, S3, Lustre, or other production network-filesystem validation.

Raw result: [`experiments/results/a100_http_60ms_2026-09-28.json`](experiments/results/a100_http_60ms_2026-09-28.json)

### Lambda attached filesystem (virtiofs)

A second A100 run used a real Lambda persistent filesystem mounted at
`/lambda/nfs/...` and exposed to the guest as `virtiofs`. The fault phase
generated direct 4 KiB random-read contention with 32 `fio` processes against
the same attached filesystem that served the training dataset.

| Phase | Throughput | Data wait | Read latency | Prefetch depth | GPU util | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| Baseline | 185.7 samples/s | 0.34% | 3.80 ms | 3.4 | 70.0% | none |
| Storage contention | 67.9 samples/s | 69.85% | 29.17 ms | 0.2 | 28.4% | remote input-storage latency |
| Recovery | 186.7 samples/s | 0.38% | 2.56 ms | 3.65 | 69.0% | none |

The contention workload itself sustained about **5.2K random-read IOPS** at
**20.2 MiB/s**, with **6.07 ms mean completion latency**. During that real
storage fault:

- training throughput fell by **63.4%**
- GPU utilization fell by **59.4%**
- measured training read latency increased by **7.7x**
- the prefetch queue nearly drained
- datapath-doctor produced a **high-confidence root-cause** diagnosis supported
  by DPD-001, DPD-004, and DPD-007

```text
real attached-filesystem contention
        |
        v
training read latency = 29.2 ms
        |
        v
prefetch queue depth = 0.2 / 4
        |
        v
training waits on input for 69.8% of step time
        |
        v
LIKELY ROOT CAUSE
remote input-storage latency is starving the training loop
```

After contention stopped, throughput returned to **186.7 samples/s**, within
**0.6% of baseline**, and datapath-doctor again reported a healthy input path.

The guest-visible filesystem type in this run was `virtiofs`. The result is
therefore described as **Lambda attached-filesystem validation**, not as an NFS
transport claim.

Raw artifacts:

- [result JSON](experiments/results/a100_lambda_virtiofs_fio32_2026-09-28.json)
- [fio log](experiments/results/a100_lambda_virtiofs_fio32_2026-09-28.fio.log)

## Measuring model-weight loading

`ModelLoadProfiler` provides opt-in timing around a caller-selected load operation. It works without PyTorch and records elapsed time, a caller-supplied source label, optional known payload size, serialization format, and success or exception type. It has no separate path field and does not store exception messages; use a non-sensitive source label.

```python
from datapath_doctor.collectors import ModelLoadProfiler

loads = ModelLoadProfiler()
state = loads.measure_load(
    torch.load,
    checkpoint_path,
    map_location="cpu",
    source="local_nvme",
    payload_bytes=checkpoint_size_bytes,
    serialization_format="torch",
)
print(loads.samples[-1].to_dict())
```

The measured interval includes only the operation passed to `measure_load`. Payload size is metadata, not a byte counter. For asynchronous GPU transfer, this timing does not establish when weights are ready on device: it adds no CUDA synchronization and makes no GPU-performance claim. Existing `StepSample` fields, rules, and training behavior are unchanged.

### Initial A100 model-weight baseline

The first repeated inference research baseline completed five fresh-process
explicit-read trials on an NVIDIA A100-SXM4-40GB. It used the public
Apache-2.0 Qwen2.5-0.5B safetensors checkpoint at revision
`060db6499f32faf8b98477b0a26969ef7d8b9987` (988,097,824 bytes). The
checkpoint was stored on the instance's Lambda persistent filesystem, exposed
to the guest as `virtiofs`; cache residency was unknown. Each trial verified
the checkpoint SHA-256, deserialized the file, initialized CUDA, copied all
tensors to the GPU, and waited for `torch.cuda.synchronize()` to return.

| Phase | Median | MAD | Min–max |
|---|---:|---:|---:|
| Explicit storage read | 1.247 s | 0.0043 s | 1.242–1.257 s |
| CPU deserialization | 0.657 s | 0.0017 s | 0.649–0.659 s |
| CUDA initialization | 0.0209 s | 0.00005 s | 0.0206–0.0225 s |
| Host-to-device call plus completion wait | 0.0731 s | 0.0013 s | 0.0717–0.0797 s |

These are software wall-clock measurements from one virtualized host, not
hardware counters or a complete model startup. The VM exposes one NUMA node,
so this run says nothing about multi-node NUMA placement. No fault was
injected, cache state was not independently measured, and no root cause or
diagnostic-accuracy claim is made. Raw manifests, checksum-validated summary,
model checksum and full environment capture are on the instance's persistent
filesystem; see `experiments/research/PROGRESS.md` for their location and the
next experiments. The analysis CLI can summarize a single verified cohort by
omitting `--candidate`.

The follow-on full-model startup cohort used the same checkpoint and tokenizer
revision in five fresh processes, loading with Transformers 4.57.6 and fp16 on
the same A100 guest. Each run made one warmup request and then generated one
token. Median/MAD/range results were:

| Stage | Median | MAD | Min–max |
|---|---:|---:|---:|
| Tokenizer load | 0.308 s | 0.0023 s | 0.305–0.456 s |
| CPU model load | 4.202 s | 0.0576 s | 4.134–6.610 s |
| CUDA initialization | 0.0254 s | 0.00016 s | 0.0252–0.0256 s |
| Model transfer plus completion wait | 0.262 s | 0.0025 s | 0.259–0.267 s |
| One-token warmup request | 0.321 s | 0.0141 s | 0.305–0.488 s |
| First-token request after warmup | 0.0202 s | 0.00014 s | 0.0201–0.0206 s |

The first-token interval includes tokenization, request tensor transfer,
generation and synchronization. All five runs returned exactly one token;
peak allocated GPU memory was 1,006,013,440 bytes in each run. The wider
first-run tokenizer, CPU-load and warmup times remain in the reported ranges;
these results are a five-run pilot on one VM, not a population estimate. The
runner and verified cohort analysis are documented in
[`experiments/research/MODEL_STARTUP.md`](experiments/research/MODEL_STARTUP.md).
These timing observations do not independently establish storage or GPU
hardware bottlenecks and do not estimate diagnostic accuracy.

### Initial 7B startup pilot

The same runner loaded public Apache-2.0 `Qwen/Qwen2.5-7B` in FP16 from four
safetensors shards totaling 15,231,271,888 bytes. Five fresh-process runs used
pinned revision `d149729398750b98c0af14eb82c78cfe92750796`. All five loaded and
returned one token without an out-of-memory failure; peak allocated GPU memory
was 15,286,414,336 bytes in every run.

| Stage | Median | MAD | Min–max |
|---|---:|---:|---:|
| Tokenizer load | 0.309 s | 0.0025 s | 0.307–0.384 s |
| CPU model load | 10.474 s | 0.0159 s | 10.458–31.178 s |
| CUDA initialization | 0.0254 s | 0.00006 s | 0.0252–0.0254 s |
| Model transfer plus completion wait | 2.385 s | 0.0087 s | 2.322–2.416 s |
| One-token warmup request | 0.233 s | 0.0044 s | 0.228–0.241 s |
| First-token request after warmup | 0.0246 s | 0.00027 s | 0.0244–0.0253 s |

The CPU model-load range includes a 31.18 s first run; it remains included in
the range and is not attributed to page cache because cache residency was not
measured. These are software phase timings from one virtualized host and a
single short prompt, not fleet or serving performance estimates. Raw data and
the verified cohort summary are on persistent storage under
`runs/qwen-7b-startup/` in the instance research directory.

### Video-generation feasibility

One public CogVideoX-2B text-to-video run used the pinned Apache-2.0 revision
`1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`, FP16, 49 frames and 50 diffusion
steps. The A100 completed generation in 85.23 s after 67.82 s in the
`pipe.to(cuda)` call plus its explicit completion wait; MP4 encoding took
1.26 s. Peak allocated GPU memory was 19,784,375,808 bytes, and the verified
MP4 artifact is 419,799 bytes. The exact model inventory, video checksum and
phase data are under `runs/cogvideox-2b/` on persistent storage.

This is one feasibility run, not a repeated cohort or latency claim. The
pipeline load interval was 2.07 s after a separate CPU load check had read the
same checkpoint, so cache state is unknown. The first launch, before
SentencePiece was installed, failed in the T5 tokenizer setup and is preserved
separately. The successful run establishes that this configuration fit on the
A100; it does not identify why model transfer took the observed time.

## Wiring it into a training job

`DataLoaderProfiler` wraps any DataLoader-like iterable and records how long
the training loop spends waiting for the next batch versus computing.

```python
from datapath_doctor.collectors.dataloader_profiler import DataLoaderProfiler
from datapath_doctor.collectors.proc_stats import DiskIOCollector, PSICollector
from datapath_doctor.engine import RuleEngine
from datapath_doctor.db import HistoryDB

loader = torch.utils.data.DataLoader(
    dataset,
    num_workers=8,
    prefetch_factor=4,
    ...,
)

profiler = DataLoaderProfiler(
    loader,
    num_workers=8,
    prefetch_factor=4,
)

disk = DiskIOCollector("nvme0n1")
psi = PSICollector()

for batch in profiler:
    outputs = model(batch)
    loss.backward()
    optimizer.step()

    sample = profiler.record_compute_done(
        queue_depth=loader_queue_depth(),
    )

    if disk_reading := disk.sample():
        for key, value in disk_reading.items():
            setattr(sample, key, value)

    if psi_reading := psi.sample():
        for key, value in psi_reading.items():
            setattr(sample, key, value)

engine = RuleEngine.with_default_rules()
findings = engine.run(profiler.samples)

HistoryDB().record_run(
    findings,
    job_name="my-training-run",
    num_samples=len(profiler.samples),
)
```

Every field on `StepSample` is optional except timestamp and step number. Rules
that do not have the telemetry they need simply decline to fire.


## Distributed rank awareness

Distributed jobs can fail at the pace of a single slow input rank. `StepSample`
therefore carries optional `rank`, `local_rank`, `world_size`, and `node_id`
fields. `DataLoaderProfiler` accepts them explicitly and can also pick up common
`torchrun` / SLURM environment variables.

`analyze_distributed()` runs the ordinary diagnostic rules independently per
rank and then compares rank-level input wait behavior:

```python
from datapath_doctor.distributed import analyze_distributed

analysis = analyze_distributed(all_rank_samples)

if analysis.straggler:
    print(analysis.straggler.message)
```

A rank is only marked as an input-path straggler when its mean data wait is both
material in absolute terms and significantly slower than the peer median. The
diagnosis intentionally says that the rank *can become the pacing rank* once
distributed steps synchronize; it does not claim to identify the exact later
collective where peers wait.

## Telemetry model

The input-path model currently supports signals in several layers.

### Training / DataLoader

- step time
- data-wait time
- compute time
- worker count
- prefetch factor
- queue depth/capacity
- mean worker CPU utilization
- worker restart count

### Local/block storage

- device name
- read throughput
- read IOPS
- disk utilization
- average I/O await
- average read size

### Storage identity

The model supports explicit storage identity instead of only a boolean
"network filesystem" flag:

- `storage_backend`
- `filesystem_type`
- legacy `is_network_fs` for compatibility

This allows future collectors to distinguish paths such as local NVMe, NFS,
Lustre, Weka, GPFS, CephFS, and FUSE-backed object storage.

### Normalized remote-storage telemetry

Protocol-specific collectors can normalize useful signals into:

- `remote_read_latency_ms`
- `remote_read_ops_per_s`
- `remote_read_bytes_per_s`
- `remote_retries`
- `remote_errors`

Protocol-specific details can remain in `StepSample.extra`.

The current network-storage rule prefers normalized remote-read latency when it
is available and falls back to block-device await for compatibility. That
fallback is treated as a **storage-latency signal**, not proof of an
NFS/Lustre/FUSE protocol-level root cause.


### Direct object-store / streaming readers

Remote loaders do not always have a meaningful block device. For direct S3,
HTTP, fsspec, WebDataset, or custom remote readers, use
`RemoteReadCollector` to instrument the read operation itself:

```python
from datapath_doctor.collectors import RemoteReadCollector

remote = RemoteReadCollector(
    storage_backend="s3",
    filesystem_type="fsspec",
)

with fs.open(path, "rb") as raw:
    f = remote.wrap_file(raw)
    payload = f.read()

reading = remote.sample()
for key, value in reading.items():
    setattr(step_sample, key, value)
```

The collector normalizes request latency, operations/second, bytes/second,
retries, and errors into the existing `StepSample` fields, so DPD-007 can work
without relying on `/proc/diskstats`.

### Linux pressure / pipeline state

- Linux PSI I/O pressure
- shuffle-buffer size/capacity/refill state
- checkpoint duration and blocking state

## Diagnostic rules

| Rule | Detects |
|---|---|
| DPD-001 | Training loop starved waiting on the input pipeline |
| DPD-002 | Block-device I/O saturation |
| DPD-003 | System-wide I/O pressure via Linux PSI |
| DPD-004 | DataLoader prefetch-buffer underrun |
| DPD-005 | CPU-bound DataLoader worker pool |
| DPD-006 | Small-file I/O overhead |
| DPD-007 | Elevated latency on network/remote-backed input storage |
| DPD-008 | Shuffle-buffer stall / undersized buffer |
| DPD-009 | Synchronous checkpoint I/O blocking training |
| DPD-010 | DataLoader worker crash/restart activity |

Rule IDs are stable and never reused.


### Async checkpoint behavior

DPD-009 only evaluates checkpoint writes explicitly marked
`checkpoint_blocking=True`. A long asynchronous flush with
`checkpoint_blocking=False` does not trigger the rule. This behavior has an
explicit regression test to protect against false positives.

## Evidence-aware correlation

A single alert is often insufficient to identify a bottleneck. The correlation
engine combines compatible findings and their evidence.

Examples:

### CPU-bound preprocessing

```text
high data-wait fraction
        +
worker CPU near saturation
        +
disk utilization remains low
        |
        v
CPU-bound input preprocessing
```

### Remote-storage latency

```text
high data-wait fraction
        +
prefetch queue repeatedly drains
        +
elevated remote-storage latency
        |
        v
remote input-storage latency
```

### Small-file dataset layout

```text
high data-wait fraction
        +
very small average read size
        +
high read IOPS
        |
        v
small-file I/O overhead
```

Confidence is derived from the strength of the available measurements. Missing
evidence lowers confidence, and contradictory signals can downgrade a diagnosis
from `root_cause` to `contributing_factor`.

Some findings deliberately remain `symptom` diagnoses. For example, worker
restarts prove worker instability but do not by themselves prove whether the
underlying cause is an OOM kill, an uncaught transform exception, remote-I/O
failure, or another process-level fault.

## Design

- `models.py` — `StepSample`, `WindowSummary`, and `Finding`.
- `engine.py` — rule registry and execution. A broken rule is isolated so it
  cannot terminate the entire diagnostic pass.
- `rules/` — one independent rule per file.
- `correlation.py` — evidence-aware diagnosis and confidence scoring.
- `distributed.py` — per-rank rule evaluation and cross-rank input-straggler analysis.
- `collectors/dataloader_profiler.py` — consumer-side DataLoader timing plus
  worker monitoring.
- `collectors/proc_stats.py` — Linux `/proc/diskstats` and
  `/proc/pressure/io` telemetry.
- `collectors/remote.py` — backend-agnostic remote/object-store read instrumentation.
- `collectors/synthetic.py` — synthetic fault scenarios used by demos/tests.
- `db.py` — SQLite run history and cross-run rule fire-rate tracking.
- `report.py` — terminal-friendly findings and correlated diagnosis output.

## Validation

Current validation includes:

- six synthetic fault-injection scenarios
- targeted positive and negative tests for individual rules
- correlation tests using real evidence values rather than only rule presence
- tests that distinguish root causes, contributing factors, and symptoms
- rank-skew tests covering a single slow DataLoader rank
- direct remote/object-store read instrumentation tests
- an async-checkpoint regression test that prevents false blocking diagnoses
- precedence tests so specific signatures such as small-file I/O outrank
  generic disk saturation

Real A100 baseline/fault/recovery validation now covers both a controlled
localhost HTTP/socket-backed input path and a real Lambda attached persistent
filesystem exposed as virtiofs. In the attached-filesystem run, direct random
read contention increased measured training read latency, drained the prefetch
queue, reduced GPU utilization and throughput, and triggered the expected
high-confidence DPD-001/DPD-004/DPD-007 diagnosis before recovery returned the
input path to healthy behavior.

Inference research is documented under `experiments/research/`. The
guest-visible cache calibration runner and its conservative interpretation
are described in `STORAGE_OBSERVABILITY.md`; attached virtiofs cache states
remain unknown because guest mincore, task `read_bytes`, and block counters do
not expose a reliable fetch signal there. The initial baseline-calibrated
inference candidate engine is described in `INFERENCE_DIAGNOSTICS.md`. Small
five-block held-out evaluations cover single-worker Qwen queueing, CPU
contention, combined CPU/storage startup and Qwen2.5-0.5B/7B memory pressure on
one A100 guest. The CPU/storage holdouts exposed cross-time calibration drift:
static timing and engine rules had false-positive rates of 0.80 on one 0.5B
cohort and 1.0 on 7B; a fresh 0.5B cohort reproduced a 0.933 rate. The
calibration-health gate abstained on all trials, preventing false positives
but also yielding zero recall. With five current healthy control runs used for
calibration, phase timing and the engine each scored 10 TP/0 FP/10 TN/0 FN on
a fresh 0.5B cohort. The earlier 7B cohort gave the engine 3/10 CPU recall
versus 10/10 for phase timing. A new prospective 7B cohort, with the scoring
method frozen, improved the engine to 9/10 CPU recall (F1 0.947, FPR 0), but
phase timing remained 10/10 (F1 1.0, FPR 0). The engine still shows no
consistent incremental value across these small cohorts. Online calibration
cost, detection latency, and full diagnostic-engine overhead remain
unmeasured. The startup measurement bundle has a separate paired overhead
study described below. A separate three-block compile experiment measured
Qwen2.5-0.5B first-call medians of 24.381 s cold and
11.303 s warm after verifying reuse of all 195 cache files; this measures one
forward, not end-to-end serving throughput.
The 7B memory-pressure replication further showed that a frozen 0.5B memory
calibration has FPR 1.0 on the larger workload; with five current 7B controls,
aligned PSI detected 5/5 fault trials while the phase-plus-PSI engine detected
4/5. The engine did not improve on the simpler signal threshold.
The same three-block protocol also completed on Qwen2.5-7B: first-call
medians were 26.908 s cold and 12.357 s warm (paired cold/warm ratio 2.182),
with verified reuse of 194 cache files. CUDA-event steady-forward medians were
21.808 ms uncompiled, 14.580 ms cold-compiled and 16.119 ms warm-compiled.
Across the two models these are narrow single-guest compile-cache observations,
not serving-throughput results. The analysis and reproduction details are in
`experiments/research/COMPILE_CACHE.md`.
Five paired 0.5B startup runs also compared the measurement bundle with a
control path: median paired readiness overhead was 8.75% with a wide -1.23–
24.53% range; median paired first-token overhead was 1.41% with a
-14.21–2.30% range. Cache state remained unknown, so these five pairs do not
establish a stable cost. A five-pair 7B extension measured +6.28% readiness
overhead (block-bootstrap interval -14.90–+12.72%) and +0.69% first-token
overhead (-3.15–+3.10%). Full diagnostic-engine overhead is still unmeasured;
see `experiments/research/INSTRUMENTATION_OVERHEAD.md`.
An exact-context calibration manager now keys profiles by pinned model revision,
workload signature, host signature, and software signature. It updates only
from explicitly attested healthy probes, bounds its rolling window, and
abstains when the matching profile is missing or stale. This API is unit-tested
and now has a chronological held-out evaluation. Across five randomized blocks
per model size, the online rule reached CPU-fault F1 0.571 on Qwen2.5-0.5B and
0.667 on 7B, below a development-frozen scheduler threshold on 0.5B and below
phase timing on 7B. Its five-block bootstrap intervals were broad. It does not
show consistent incremental value. Details and restrictions are in
`experiments/research/INFERENCE_DIAGNOSTICS.md` and
`experiments/research/PROGRESS.md`.

An isolated vLLM 0.9.2 localhost cohort completed five singleton groups and
five four-request burst groups on each Qwen model. All requests completed.
Median TTFT increased from 6.368 to 12.850 ms on 0.5B and from 15.586 to
31.476 ms on 7B while group throughput rose. Request-wait gauges were sampled
only at group boundaries and stayed zero, so these runs do not establish a
measured transient queue peak or production network behavior. SSE chunk gaps
are not exact per-token latency, and serving diagnostic overhead was not
measured. The persistent manifests and raw analysis artifacts are described in
`experiments/research/PROGRESS.md`.
On those 7B telemetry records, post-phase decision computation took 20.22 us
median for the evidence engine (per-trial bootstrap 95% interval 19.87–24.83 us),
compared with 0.59 us for phase timing. This does not measure onset-to-alert
latency or complete online engine overhead.
Five paired local-ext4 model-load trials also established model-weight cache
state immediately before deserialization: cold files were 0% resident and
warm files 100% resident, with process `read_bytes` of 988 MB cold versus
zero warm. Paired model-load time was 0.553 s slower cold (MAD 0.056 s, range
0.497–0.833 s); readiness and first-token differences overlapped. See
`experiments/research/MODEL_CACHE.md` for checksums and raw cohort location.
On Qwen2.5-7B, the same verified cache procedure measured a +4.333 s paired
cold model-load penalty (MAD 0.193 s, range 4.126–4.631 s) across five pairs;
cold runs read 15.23 GB and warm runs read zero. First-token differences
still overlapped zero.
In a separate five-cold/five-warm 0.5B cache holdout, timing-only, a
normalized-read threshold, and the engine each scored 5 TP/0 FP/5 TN/0 FN.
The engine added no measured advantage, and the perfect-score bootstrap
intervals are degenerate. Details and the held-out artifact hash are in
`experiments/research/MODEL_CACHE.md`.

The bounded, process-isolated CPU contention pilot is specified in
`experiments/research/CPU_CONTENTION.md`.
The software-injected chunked-read delay cohort is specified in
`experiments/research/READ_DELAY.md`; its label explicitly excludes network
or remote-filesystem conclusions.
The pageable/pinned H2D pilot and its host-delay control are described in
`experiments/research/H2D_TRANSFER.md`.
The independently verified local-ext4 direct-read storage-contention pilot,
including its two-block limits and unsuccessful helper attempt, is documented
in `experiments/research/STORAGE_CONTENTION.md`.
The process-bounded memory-pressure cohort, held-out evaluation and PSI/cgroup
interpretation are documented in `experiments/research/MEMORY_ALLOCATION.md`.
The bounded two-client FIFO inference queue cohort and its CUDA-event timing
boundaries are documented in `experiments/research/INFERENCE_QUEUE.md`.
TorchInductor cold/warm compilation-cache timing and the current
checkpoint/restore support boundary are documented in
`experiments/research/COMPILE_CACHE.md`.
The paired instrumented/control startup protocol is documented in
`experiments/research/INSTRUMENTATION_OVERHEAD.md`.
The per-file local-ext4 model-weight cache protocol and its unknown-state
rules are documented in `experiments/research/MODEL_CACHE.md`.
The fixed-affinity no-fault baseline runner is documented in
`experiments/research/INFERENCE_BASELINE.md`; the completed balanced CPU/storage
holdouts, calibration drift results, current-control evaluation, and remaining
diagnostic limitations are in `experiments/research/COMBINED_CONTENTION.md`.
Combined CPU and storage helper limits, isolation, cleanup and independent
delivery checks are documented in `experiments/research/COMBINED_CONTENTION.md`.
The proposed multi-GPU and multi-node experiment stages, telemetry contract,
clock-error handling, and failure tests are specified in
`experiments/research/DISTRIBUTED_EXPERIMENT_FRAMEWORK.md`; this is a design
plan and has not been implemented or measured.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## License

Apache-2.0
