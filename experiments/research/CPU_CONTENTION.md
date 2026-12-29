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
