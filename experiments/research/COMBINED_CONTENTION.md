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

## Corrected A100 result

The corrected five-block cohort is
`db99a790a2414d568d7bbf73c953b1bb`; all 25 model startups completed and all
10 injected storage helper trials and 10 injected CPU helper trials passed
their independent delivery checks. Each storage helper read exactly
536,870,912 bytes and reported the same `read_bytes`; target model-load
`read_bytes` was 988,098,560 bytes in every condition. The root-device sector
delta was 2,978,456 sectors in each storage trial. CPU helper time was
17.36/0.275/16.41–18.68 s median/MAD/range.

Paired model-load differences from baseline across five block medians were:

| Condition | Median difference | MAD | Min–max |
|---|---:|---:|---:|
| Storage | -0.0579 s | 0.0236 s | -0.1743 to -0.0343 s |
| CPU | +0.4801 s | 0.0748 s | +0.2586 to +0.5625 s |
| Combined | +0.5123 s | 0.0645 s | +0.0780 to +0.6115 s |
| Recovery | -0.0866 s | 0.0376 s | -0.1242 to +0.0653 s |

Storage delivery produced no model-load slowdown in this cohort. The CPU
contender slowed model load in all five paired blocks. The combined effect
was close to the CPU-only effect, but the CPU-by-storage interaction median
was +0.1893 s (MAD 0.0673 s, range -0.4503 to +0.2925 s); the wide range
does not support a stable synergy claim.

System-wide CPU PSI did not corroborate CPU helper activity. Its `some`
fraction median was 0.1693 at baseline, 0.1541 for CPU-only and 0.1510 for
combined; paired CPU-minus-baseline PSI difference was -0.0152 (MAD 0.0032,
range -0.0193 to -0.0064). Applying the current CPU rule with the five
baseline trials as development calibration yielded `symptom` for all five
CPU-only faults; combined yielded four symptoms and one trial with no
CPU-model-load finding. This is a concrete localization miss for available
system-wide PSI, not a held-out false-negative estimate. Per-cgroup or
per-CPU run-queue evidence remains needed.

The validating `analysis.json` SHA-256 is
`10bbdd6cd568467e69873dceb7b858c286a6398e8ecffa9b9cf46ec68a4bfb25`.
The persistent directory contains per-trial manifests, target raw evidence,
helper counters and logs. Reproduce the analysis with:

```bash
PYTHONPATH=src python -m datapath_doctor.combined_contention_analysis \
  /persistent/runs/combined-contention/db99a790a2414d568d7bbf73c953b1bb \
  --output /persistent/runs/combined-contention/db99a790a2414d568d7bbf73c953b1bb/analysis.json
```

## Held-out combined study proposal

This follow-up is prepared but not authorized or run. It uses five randomized
blocks of the same five conditions on the current A100. Each block contains
baseline, storage-only, CPU-only, combined CPU/storage, and recovery. The
existing development cohort remains frozen. A separate ten-run no-fault
baseline cohort on the current instance will calibrate model-load time and
per-process scheduler wait before the held-out labels are opened.

The resource bounds are unchanged from the corrected development cohort:

- 25 fresh Qwen2.5-0.5B startup processes, each capped at 60 seconds.
- Storage helper only in five storage-only and five combined trials. It reads
  the dedicated 256 MiB same-ext4 payload twice with paced, aligned 4 MiB
  `O_DIRECT` requests: 512 MiB per trial and 5 GiB maximum across the cohort.
- CPU helper only in five CPU-only and five combined trials. It is one nice-10
  process on target CPU 0, with a finite 35 second cap. The target is pinned
  to CPUs 0 and 1; the storage helper is pinned to CPU 2.
- Helpers and targets use separate process groups. The supervisor records
  their PIDs and terminates only those groups after each trial. The CPU helper
  has a finite stop, and the storage helper is allowed to finish its fixed
  transfer before cleanup.
- Same-filesystem guard, helper process I/O and ext4 sector delta independently
  verify storage delivery; helper CPU-time delta verifies CPU delivery. No
  global cache drop, cgroup setting, swap, device setting, or host-wide
  affinity is changed. Cache state is not inferred from `mincore` advice.
- Per-trial manifests, raw counters and logs remain on the attached persistent
  filesystem. Failed and unverified trials remain in the cohort.

The current-instance no-fault baseline work is not fault injection. The 25
trial held-out cohort still requires explicit user authorization because it
creates bounded CPU contention and 5 GiB of direct storage reads.

The ten-run current-instance no-fault calibration completed as cohort
`2e13d1874aa444beb9b24b81e6b932c7`. Model-load median/MAD/range was
4.154/0.035/4.072–4.251 s. Process runnable-wait fraction was
2.150/0.138/1.632–2.306. All child manifests and logs validated; the cohort
summary SHA-256 is `a8779bb2d1e0680c6047c86c8ee06d69c47a78dd598cba3a2224d86c5304cb8d`.
`combined_inference_evaluation.py` is ready to compare the held-out CPU-root
candidate against phase timing and an independent scheduler-wait threshold.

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
