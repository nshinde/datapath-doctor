# Bounded memory allocation cohort

This cohort separates physical memory allocation from memory pressure. The
fault helper allocates and touches 4 GiB in one child process, pinned to a CPU
outside the model's fixed two-CPU affinity. It holds the allocation for at
most 30 seconds and is terminated only through its recorded process group.
The Qwen2.5-0.5B model runner has a 60-second cap. Five randomized blocks
contain baseline, fault and recovery trials. The model weight file receives
file-scoped `POSIX_FADV_DONTNEED` advice before every trial; the target's
model-load `read_bytes` is recorded independently.

No cgroup limits, swap settings, host memory controls or other system-wide
settings are changed. Allocation delivery is checked using helper RSS,
`memory.current` in the inherited session cgroup, and host `MemAvailable`.
Memory pressure is evaluated separately using the session cgroup's
`memory.pressure` and `memory.events` plus system-wide `/proc/pressure/memory`.
If the allocation is verified but pressure signals remain normal, report a
bounded allocation with no observed memory pressure; do not label it a
memory-pressure fault.

## A100 observability preflight

The replacement A100 reported 226,763,264 KiB `MemTotal` and 223,498,916 KiB
`MemAvailable`. The active user session cgroup exposed `memory.current`,
`memory.high`, `memory.max`, `memory.events` and `memory.pressure` as readable
files, but `memory.high` and `memory.max` were both `max` and not writable.
At preflight, cgroup and system memory PSI totals were zero. This supports a
process-local allocation experiment but not a cgroup-limited pressure test.
The allocation cohort results are pending.

## Reproduction

Run on the research A100 from a clean committed checkout with the persistent
inference environment. Model files and output artifacts must stay outside the
checkout; the model copy should be on local ext4.

```bash
PYTHONPATH=src /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  experiments/research/run_memory_allocation_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --model-python /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  --repetitions 5 --seed 8103 --cpus 0 1 \
  --budget-authorization "user-authorized bounded 4 GiB memory allocation" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/memory-allocation
```

Keep failed or ineffective trials in the cohort. Use helper RSS to verify the
allocation and PSI/events to determine whether it produced actual pressure.
