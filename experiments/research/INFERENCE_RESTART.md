# Inference research checkpoint — December 21, 2026 (Pacific)

This branch continues research/experiment-evidence-schema, commit
6bc85caa8bf9f9747b26f59e8f1055ff4339d129. Preserve training compatibility.
The earlier charter's independence, authorization and evidence rules apply.

## Verified state

All 66 tracked text files at the base commit were retrieved from GitHub and
checked against their Git blob SHA-1. In a CPU-only Python 3.12 environment,
the original source suite gave 114 passed, 2 skipped; after the new phase
comparison tests, 124 passed, 2 skipped. The skipped tests require PyTorch
and safetensors, which were not installed. No new hardware data was
collected, no GPU was visible, no cloud resources were booked, and no fault
injection was performed.

The two archived A100 training experiments are existing evidence, not
reproduced here. They concern localhost HTTP delay and attached virtiofs
storage contention, not native NFS/RDMA transport.

## New offline analysis

The explicit-read runner produces one validated manifest per trial. Compare
groups of independent fresh-process trials only after collecting them:

```bash
python -m datapath_doctor.weight_load_analysis \
  --schema experiments/research/experiment-record.schema.json \
  --baseline /runs/baseline/*/manifest.json \
  --candidate /runs/candidate/*/manifest.json
```

Arguments must point to actual run manifests; the paths are examples.
The default requires five trials per cohort. The comparison verifies evidence
and raw checksums, unique run IDs, completed runs, checkpoint identity,
matching recorded configuration, phase sequence, successful transfer
completion callbacks when CUDA is selected, and consistency of manifest
metrics with raw observations. It reports median, median absolute deviation
(MAD), min/max, absolute delta, and ratio by phase. A 20% and 10 ms increase
are initial heuristic thresholds, not significance or calibrated confidence.
The output includes raw checksums, run IDs and no root-cause assertion.
Keep excluded/failed runs separately in the trial ledger; do not silently
discard failures or replace them with successful retries.

JSON output can be redirected to an analysis artifact outside the checkout.
This code observes phase regressions, not physical hardware causes or
end-to-end inference latency. Use independent counters and controlled
interventions to subsequently validate diagnoses.

## Controlled experiments (publication gate)

| ID | Workload / comparison | Ground truth and evidence | Status |
|---|---|---|---|
| T01 | Reproduce archived A100 training tests | Trial logs, real I/O evidence, recovery | Archived only |
| I01 | Repeated single-shard explicit read + CUDA transfer | Fixed checkpoint/revision/hash; healthy, isolated read contention, recovery; block I/O counters | Runner and comparator ready; GPU runs pending |
| I02 | CPU deserialize and host-to-device path | CPU affinity/pressure, pinned/pageable policy, CUDA events; separate from storage | Planned |
| I03 | Full pinned public model startup and first successful inference | Runtime stage timestamps, readiness, first-token/frame time; independent profiling | Planned |
| I04 | Remote storage/transfer | Dedicated NFS or object storage and link throughput/latency; no transport inference from filesystem name | Planned |
| I05 | Multi-GPU/node synchronization and shard-ready skew | Rank-local clocks and causal dependencies, NCCL counters | Planned |
| I06 | Snapshot restore and compile-cache hit/miss | Real compatible checkpoint/restore runtime; separate cache and warmup | Planned |
| I07 | Concurrent inference sessions and fleet decisions | Session IDs, handoffs, queue delay, deadline misses and measured goodput | Planned |

First authorize an isolated GPU instance with a hard budget and a fixed time
limit; record GPU model, driver, CUDA/PyTorch and checkpoint provenance, CPU/NUMA,
storage identity, link topology and trial order. Prefer a single A100 first.
Use a small public safetensors shard within the runner's byte ceiling.
Compare healthy and candidate groups within the same recorded configuration;
collect independent evidence of actual cache state, storage traffic and
contention. Current runner does not inject faults or independently verify
cache state. Add a supervised, explicitly authorized fault harness before
fault experiments. Never run contention on shared or production nodes.

Minimum five trials per condition for an initial pilot; expand sample size
based on variability. Randomize or balance condition order when possible,
record recovery and exclude download/hash preparation from timed I/O phases.
Track failed attempts and report all exclusions. Record resource usage, trial
duration, actual command/configuration, raw output checksums and instrumentation
overhead versus uninstrumented runs. Run CPU workflow tests with installed
PyTorch and safetensors before GPU use.

## Paper scope

Prioritize I01–I04 plus T01 and a held-out diagnosis evaluation. Extend to I05
when authorized hardware is available. Snapshot, session and fleet are valuable
extensions but should not block a focused paper or appear as validated
contributions without data. Read paper/OUTLINE.md for the claim boundaries.
