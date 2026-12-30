# Combined CPU and storage contention cohort

This experiment tests whether the diagnostic evidence remains separable when
two bounded helper processes overlap Qwen2.5-0.5B startup on guest ext4. Each
balanced block contains baseline, storage-only, CPU-only, combined, and
recovery conditions in a seeded random order. Five blocks produce 25 fresh
model-startup processes. The target is pinned to two guest CPUs. The CPU helper
is a single lower-priority process pinned to one target CPU; the direct-read
helper is pinned to CPU 2, outside the target affinity.

The storage helper reads the dedicated 256 MiB payload twice with aligned
4 MiB `O_DIRECT` requests and 40 ms pacing, for exactly 512 MiB per
storage-containing trial. Storage delivery is accepted only when helper byte
count, helper process `read_bytes`, and root-device sector delta all confirm
the read. CPU delivery is accepted only when the helper's `/proc/PID/stat`
CPU-time delta is greater than 0.1 seconds. The target model-load interval and
its process I/O are collected independently. Before each trial, the runner
issues file-scoped `POSIX_FADV_DONTNEED` for model weight files and retains the
target's actual `read_bytes`; it does not claim a cold state from advice alone.

Bounds and cleanup:

- Up to five balanced blocks, each with one trial per condition.
- At most 512 MiB direct reads in each storage-only and combined trial: 5 GiB
  total across five blocks.
- One lower-priority CPU helper per CPU-only or combined trial, capped at 35 s.
- One target startup process per trial, capped at 60 s.
- Helpers use separate process groups and are stopped by recorded PID/process
  group only. No cgroup, global affinity, cache-drop, swap, device, or host
  settings are modified.
- The persistent output root holds per-trial manifests, raw telemetry, logs,
  child model-run evidence and a cohort summary. Failed or unverified trials
  remain in place.

All conditions run on one guest ext4 block device. This does not test virtiofs,
network storage, or actual host memory pressure. System-wide PSI cannot assign
CPU pressure to the target. The cohort is for development and rule evaluation;
reserve held-out blocks and conditions before tuning diagnostic thresholds.
The runner rejects a payload on a different guest filesystem from the model,
because virtiofs reads cannot be confirmed using the root ext4 sector counter.

## Preserved setup-mismatch cohort

The first five-block run `8d4e5483f0e84ca6851f44466fcefeb1` was launched with
the payload under persistent virtiofs. The helper reported its requested
512 MiB read, and CPU helpers verified, but helper `read_bytes` remained zero
and root-device sectors did not include the helper reads. Storage-only and
combined trial manifests therefore have failed status. Keep these results as
an unsupported-storage-observability setup failure; they are excluded from
storage-effect and combined-fault statistics. The later same-filesystem guard
prevents repeating this mistake.

```bash
PYTHONPATH=src /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  experiments/research/run_combined_contention_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --payload /home/ubuntu/inference-research/repro-inputs/storage-contention/payload.bin \
  --model-python /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  --target-cpus 0 1 --storage-cpu 2 --repetitions 5 --seed 4481 \
  --budget-authorization "user-authorized bounded combined fault experiment" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/combined-contention
```
