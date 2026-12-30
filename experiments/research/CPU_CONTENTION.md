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

## Phase-aligned telemetry rerun

A second balanced cohort,
`a31d476e07c24527b17fff97510bd533`, was run after adding task `/proc/self/io`
and system CPU PSI snapshots around model load. It completed five trials per
condition. Model-load median / MAD / range was 4.1026 / 0.0042 /
4.0614–4.1173 s baseline, 4.4467 / 0.0843 / 4.1681–4.5311 s fault, and
4.1211 / 0.0184 / 4.0770–4.1395 s recovery. Paired fault-minus-baseline
median was 0.3486 s (MAD 0.0757 s, range 0.0515–0.4243 s). Fault helpers
again consumed about 0.983 of one CPU at the median.

System CPU PSI `some` fraction over the model-load phase had median 0.1267
(MAD 0.0026, range 0.1241–0.1333) at baseline, 0.1188 (MAD 0.0047,
0.1141–0.1319) under fault, and 0.1286 (MAD 0.0027, 0.1225–0.1317) in
recovery. It did not rise during fault trials. Process `read_bytes` was zero
for these ext4 model-load phases. The baseline-calibrated prototype returned
`symptom / insufficient` on all five fault runs because the aligned CPU PSI
did not corroborate the slow phase; it did not name a CPU root-cause
candidate. This is an observed localization miss for a CPU-local fault under
system-wide PSI on a 30-vCPU guest, not a validated false-negative rate. The
result supports collecting narrower per-cgroup or per-CPU run-queue telemetry
before making CPU-cause claims. Full validated analysis is in the cohort's
`validated-analysis.json`.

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

## Per-process scheduler wait and held-out evaluation

`run_model_startup.py` now snapshots `/proc/self/task/*/schedstat` before and
after `model_load`. It sums each observed thread's scheduler wait counter and
reports the delta in seconds divided by phase wall time. The normalized sum
can exceed one because multiple runnable threads contribute; it is not CPU
utilization. Threads created during model load can change the observed task
set. PSI remains a separate, system-wide signal. The diagnostic CPU rule
accepts either elevated aligned CPU PSI or elevated per-process runnable wait
as corroboration for an elevated model-load phase. Injected helper CPU time is
independent ground truth and is not an engine input.

The scheduler signal was developed on 0.5B cohort
`ebf2830c43264b29b9200e41b82ef031` (seed 47114) and evaluated on a separate
cohort `9ba4fff1d7c14583aa728b33cc3e07c3` (seed 47115) with a distinct prompt
fingerprint. Both completed 15 trials across five balanced blocks, on the same
pinned model revision and two-CPU target affinity.

In development, paired fault-minus-baseline model-load time was +0.372 s
median (MAD 0.048 s, range +0.231–+0.535 s). The engine returned a CPU
root-cause candidate in four of five fault trials and a symptom in one; system
CPU PSI did not rise. This is rule-development evidence only.

On held-out trials, model-load time was 4.130/0.028/4.063–4.219 s baseline,
4.501/0.040/4.316–4.541 s under contention, and 4.163/0.045/4.078–4.239 s in
recovery (median/MAD/range). Paired fault-minus-baseline model-load difference
was +0.371 s (MAD 0.080 s, range +0.176–+0.450 s). Normalized scheduler-wait
medians were 2.121 baseline, 2.970 fault, and 1.685 recovery. Paired
fault-minus-baseline scheduler-wait difference was +1.361 (MAD 0.285, range
+0.696–+1.646). Fault helpers independently used median 0.982 of one CPU
(range 0.973–0.989).

Held-out classification used five verified CPU faults and ten baseline or
recovery trials. Timing-only gave 5 TP, 2 FP, 8 TN, 0 FN (precision 0.714,
recall 1.0, F1 0.833, FPR 0.20). A development p95 threshold on both
model-load time and scheduler wait gave 5 TP, 1 FP, 9 TN, 0 FN (precision
0.833, recall 1.0, F1 0.909, FPR 0.10). The evidence engine gave 5 TP, 0 FP,
10 TN, 0 FN (precision, recall, F1 and top-1 CPU localization 1.0; FPR and
positive abstention 0). The five-block bootstrap intervals for the two
perfect methods are degenerate because all resamples preserve their observed
classifications; they are weak uncertainty evidence. One baseline and one
recovery trial received a symptom finding, but neither was labeled a CPU root
cause. This is evidence that per-process scheduler wait improved localization
on this treatment. It remains one model, one A100, five positive blocks, and
one CPU injection method; it is not a general accuracy claim. Online detection
latency and paired instrumentation overhead remain unmeasured.

The separate Qwen2.5-7B CPU cohort attempt is preserved. Its first recovery
trial exceeded the 30-second target cap under two-CPU affinity before emitting
phase data; the GPU was idle after cleanup. It is excluded from effect and
diagnostic metrics and documents a workload-specific runner timeout. Failed
cohort ID: `fb503faf1b8f44b588e99579bfa5a93d`.

Persistent artifact SHA-256 values: development cohort summary
`dee173fe23fc4794e5b1fa199a2a1b48fd4e818fd9908ca37614731fd9c3d103`,
development `cpu-analysis.json`
`6fe92d517d23e5b76d5b5d35b4862f12055d152b0f28205870b33c8d8874e78c`, held-out
cohort summary `fd674e50d6e15d849db61adf64c5a29ae448b006b5f4da06a366393aaf1a1456`,
and held-out `cpu-evaluation.json`
`d2ca801a3673a6b82b2f7081ea5b26c8650d1d29359aa5d8cf26bb12ded26cb4`.
Each trial manifest validates its referenced artifacts; the evaluator records
both cohort summary hashes and the pinned model revision.
