# CPU contention pilot

The first authorized fault class targets CPU contention during Qwen2.5-0.5B
startup. The measured phase is the runner's full `model_load` phase, including
weight reads and deserialization; the experiment does not claim that all time
in this phase is deserialization.

## Isolation and limits

- Use the local ext4 model copy at
  `/home/ubuntu/inference-research/models/Qwen2.5-0.5B` for every condition.
- Pin the target model process to the same two guest CPUs for baseline, fault,
  and recovery.
- In fault trials, start one helper pinned to one of those CPUs at nice level
  10. Stop it immediately after the target process exits.
- The model runner has a hard 30-second process-group timeout. Cleanup sends
  TERM and then KILL only to recorded process groups. The helper also has a
  35-second self-exit deadline as a final bound.
- No system-wide CPU affinity, cache eviction, cgroup, kernel, or host setting
  changes are made. No model files are written or altered.

## Design and ground truth

The runner uses five balanced blocks. Each block contains one baseline, one
fault, and one recovery trial in a seed-randomized order (seed 4601). The model
revision, dtype, local-ext4 path, target CPU affinity, and inference workload
remain fixed. Each child startup run has its own validated manifest, raw
measurements, logs, and checksums. The cohort summary reports sample count,
median, MAD, and the observed range for model-load time by condition.

Fault ground truth is independent of model phase timing: the supervisor
records the helper PID, its pinned CPU, nice level, task CPU-time delta, and
CPU fraction during the trial. The fault condition is considered delivered
only when the helper has positive measured CPU time. This verifies an active
contender on a target CPU; it does not prove that deserialization alone was
delayed. The model files are on ext4, but page-cache state is neither forced
nor assumed, so cache condition is recorded as unknown. Balanced order limits
simple time-order bias; the five-trial cohort remains a pilot, not a final
held-out diagnostic evaluation.

## First pilot result

The first attempt is preserved separately at cohort
`80d03ce2416240b4bc46d4e7ac72afe0`. Its first injected trial completed and
the helper used 0.986 of one CPU, but its following recovery supervisor
manifest failed semantic validation because disabled-fault metadata had the
wrong authorization value. That attempt stopped before further trials and is
not part of the result below.

The corrected, complete cohort is
`90893a92f2ee4d6a91e4e2c353fa1e92`. All 15 child startup runs and supervisor
manifests completed. Across five trials per condition, model-load median / MAD
/ min–max were 4.0635 / 0.0258 / 4.0343–4.0899 s at baseline, 4.3221 / 0.0333
/ 4.2887–4.4792 s under contention, and 4.0894 / 0.0239 / 4.0650–4.1274 s
in recovery. The five within-block fault-minus-baseline differences had
median 0.2787 s, MAD 0.0465 s, and range 0.2322–0.4157 s; every block's fault
phase was slower than its baseline. The helper consumed median 0.976 of one
CPU (MAD 0.0078, range 0.968–0.986), confirming the intended contender ran.
Recovery and baseline ranges overlap. The observed model-load increase is
consistent with CPU contention in this pilot, but the phase includes both
file-read and deserialization work, cache state is unknown, and this is not
held-out diagnostic accuracy or a causal estimate for other workloads.

## Reproduction

From a clean committed research checkout on the A100 guest:

```bash
python experiments/research/run_cpu_contention_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 5 --seed 4601 --cpus 0 1 \
  --budget-authorization "user-authorized bounded fault pilot" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cpu-contention
```

The output directory contains one supervisor manifest and raw record per
trial, each child runner's original model manifest and raw file, and a
cohort-progress record that is updated after each completed trial. Preserve
failed and timed-out runs. Verify all five blocks completed, every fault trial
has helper CPU-time evidence, and recovery is consistent with baseline before
interpreting the condition effect.
