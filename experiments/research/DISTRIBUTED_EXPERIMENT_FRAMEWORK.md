# Multi-GPU and Multi-Node Experiment Framework

**Status: design only. No multi-GPU or multi-node measurement was run.**

This plan extends the current single-guest, single-A100 experiment contract.
It is for a future authorized allocation and does not imply that the present
instance can test multiple devices, hosts, RDMA, or a production network.

## Experimental stages

1. **Single-host, multiple GPUs.** Hold the model, request schedule, CPU
   affinity, NUMA policy, software image, and input bytes fixed. Randomize
   single-GPU and multi-GPU placements by block. Record per-GPU UUID, PCI BDF,
   link state, process-to-device mapping, and per-rank CUDA-event intervals.
   First validate a no-fault scaling baseline; then inject a bounded fault on
   one identified device or process and verify delivery from independent
   per-device telemetry.
2. **Multiple hosts over TCP.** Keep the same model revision and workload
   schedule, record one host manifest per node, and add a per-node monotonic
   clock calibration exchange with an uncertainty bound. Measure application
   request spans and transport counters at both endpoints. TCP experiments
   must not be described as RDMA measurements.
3. **RDMA or other specialized transport.** Treat this as a separate cohort
   requiring supported hardware, transport-specific counters, and verified
   device/port mapping. Do not infer transport health from host timing alone.

Each stage uses its own development and held-out cohorts. Fault type, severity,
block order, workload seed, expected helper behavior, and rollback are fixed in
the experiment plan before held-out labels are opened. Run baseline, fault,
and recovery trials in balanced randomized blocks. Record both helper delivery
and measured workload impact; a helper counter alone is not evidence of a
performance effect.

## Run layout and records

Each run is written to a unique directory on persistent storage:

```text
<cohort>/<run-id>/
  cohort-plan.json
  controller-manifest.json
  hosts/<host-id>/host-manifest.json
  hosts/<host-id>/rank-<rank>/manifest.json
  hosts/<host-id>/rank-<rank>/raw.json
  hosts/<host-id>/telemetry.jsonl
  analysis.json
  SHA256SUMS
```

The experiment-level plan pins model repository/revision and file checksums,
tokenizer, dtype, prompt/input checksums, request schedule, random seed,
fault condition and limits, code commit, environment lock, and the expected
host and rank count. Every host manifest records OS/kernel, driver/runtime,
CPU model and affinity, NUMA placement, memory limit, storage mounts, network
interfaces, GPU UUID/model/PCI BDF, CUDA runtime, and clocks where accessible.
Unknown or unsupported fields are explicit `unknown` values rather than
inferred from timings.

Every event carries `run_id`, `host_id`, `process_id`, global rank, local rank,
device UUID, sequence number, host monotonic timestamp, and UTC timestamp.
Cross-host ordering is reported only when the measured synchronization error
bound is smaller than the interval being compared. Otherwise, use per-host
durations and end-to-end request spans without claiming a global event order.
CUDA event intervals are reported separately from host launch and synchronization
waits; event elapsed time is not labeled physical PCIe or NVLink traffic.

## Independent evidence and diagnosis

Collect telemetry at the narrowest supported scope: process, cgroup, GPU,
device link, network interface, filesystem, and serving request. Keep raw
counters and collection timestamps. Calibrate each signal against no-fault
controls on the same host/context; mark missing or unsupported evidence as such.
Cross-layer findings carry one of `root_cause_candidate`,
`contributing_factor`, `downstream_symptom`, or `insufficient_evidence`, plus
the supporting and contradicting signals. A treatment can be labeled
`delivered=true` while its measured performance effect is `not_demonstrated`.

Independent fault verification must not be fed into the diagnostic under test.
For example, an injected network delay is verified with sender/receiver helper
counters or a transport-level trace, while the diagnostic sees only production
telemetry. Evaluate timing-only, independent threshold, static calibration,
and the evidence engine on the same frozen held-out trials. Report precision,
recall, F1, false-positive rate, top-k localization, abstention, decision and
fault-detection coverage, detection latency, and instrumentation cost with
block-aware uncertainty.

## Failure and safety handling

The controller writes an immutable plan and a `started` record before workers
launch. Each worker uses a bounded cgroup or process group, unique output path,
and an unconditional cleanup handler. The controller records missing workers,
partial outputs, timeouts, and cleanup status as failed or incomplete runs; it
does not silently drop them. Collection failure is a diagnostic outcome, not a
reason to impute zero. Host-level fault injection remains disabled unless the
operator has explicitly approved that exact condition, resource limit, and
rollback plan.

Before a future multi-node run, test the controller and schema with synthetic
records for clock skew, packet loss, worker crash, duplicate events, rank
reordering, missing telemetry, inconsistent model checksums, and interrupted
artifact upload. These are software tests and must remain distinct from GPU
measurements.

## Current limits

The current A100 guest exposes one GPU and one NUMA node. Its virtualized
network/storage view cannot establish native NFS or RDMA behavior. No distributed
runner, multi-host coordination, synchronized clock error bound, NVLink
measurement, or multi-GPU diagnostic result is implemented or validated yet.
The design must be converted into a schema, runner, synthetic failure tests,
and a pre-registered held-out protocol before any multi-node result is claimed.
