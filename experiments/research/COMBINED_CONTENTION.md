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

## Held-out combined study

This follow-up used five randomized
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

The current-instance no-fault baseline work is not fault injection. The
bounded 25-trial cohort was explicitly authorized and completed.

The ten-run current-instance no-fault calibration completed as cohort
`2e13d1874aa444beb9b24b81e6b932c7`. Model-load median/MAD/range was
4.154/0.035/4.072–4.251 s. Process runnable-wait fraction was
2.150/0.138/1.632–2.306. All child manifests and logs validated; the cohort
summary SHA-256 is `a8779bb2d1e0680c6047c86c8ee06d69c47a78dd598cba3a2224d86c5304cb8d`.
`combined_inference_evaluation.py` is ready to compare the held-out CPU-root
candidate against phase timing and an independent scheduler-wait threshold.

### Held-out result and failure analysis

The held-out cohort is `bad15442376f41f88d9c32186844b375`. All 25 targets
completed, all ten CPU helper deliveries and ten storage deliveries passed
independent confirmation, and all parent and child records validated. Each
storage helper read 536,870,912 B; each reported 536,870,912 process `read_bytes`
and the ext4 device advanced 2,978,456 sectors. Verified CPU helper CPU time
was 17.34/0.10/16.87–20.66 s median/MAD/range.

Across the five randomized blocks, model-load median/MAD/range in seconds was
baseline 4.338/0.031/4.307–4.404, storage 4.362/0.039/4.323–4.428, CPU
4.977/0.007/4.970–5.098, combined 4.985/0.082/4.765–5.069, and recovery
4.406/0.051/4.355–4.514. Paired effects were CPU-baseline +0.662 s
(MAD 0.023, range +0.582–+0.695), combined-baseline +0.668 s (MAD 0.093,
range +0.362–+0.761), storage-baseline +0.015 s (MAD 0.009,
range -0.050–+0.121), and recovery-baseline +0.048 s (MAD 0.007,
range +0.003–+0.175). The observed storage treatment did not slow startup
consistently. Process runnable-wait CPU-minus-baseline was +2.501 (MAD 0.052,
range +2.257–+2.552); system CPU PSI instead decreased by 0.0272 (MAD
0.0029, range 0.0220–0.0301).

The frozen external-baseline evaluation scored timing-only and the engine at
10 TP, 12 FP, 3 TN, 0 FN (precision 0.455, recall 1.0, F1 0.625, FPR 0.80).
The scheduler-only threshold scored 10 TP, 15 FP, 0 TN, 0 FN (precision 0.40,
F1 0.571, FPR 1.0). The engine's top-1 CPU localization was 1.0 among ten
verified CPU-helper positives, but it labeled all five recovery runs and four
storage-only runs as CPU root-cause candidates. This is not useful overall
localization and the engine showed no improvement over timing-only. The
separate held-out baseline's process runnable-wait median (3.493) exceeded the
development baseline median (2.150), causing drift-related false positives.
The independently verified helper-delivery label proves intervention
delivery, not that each positive-labeled trial was causally slowed.

Raw results, evaluation, and paired analysis remain on persistent storage in
`runs/combined-contention-holdout/bad15442376f41f88d9c32186844b375/`.
Summary SHA-256 is `1566846fde35952920f01b4b5af1b46d6465ccc9d89ffde4cf000ab0894e25c6`;
evaluation SHA-256 is `41083be070d2eaf737e928159a2a9394bfc37c22d6e46b54bbdb19391fa741dc`;
paired analysis SHA-256 is
`a7981abca4274eb44bce4e8b02abcaabd884c45ad7ec9c1250e96ec1c76d7ec1`.
Treat this as the primary held-out result. Any drift-aware rule revision must
be evaluated on a new untouched cohort.

### Calibration-health abstention analysis

The evaluator now also checks the five known healthy baseline trials in each
cohort against the frozen development bands. The gate uses the existing robust
multiplier and flags calibration health when outliers appear in both phase
timing and subsystem-signal families. Applying it retrospectively found drift
in model load, CPU PSI, and runnable-wait for both models. On the 0.5B holdout,
the gate reduced FPR from 0.80 to 0 by abstaining on all 25 trials; recall was
0 and positive abstention 1.0. The gate therefore avoids unsupported root
causes but provides no localization coverage under drift. This comparison
uses known controls from the evaluated cohort and is not an online evaluation.
The expanded 0.5B evaluation SHA-256 is
`41083be070d2eaf737e928159a2a9394bfc37c22d6e46b54bbdb19391fa741dc`.

## Qwen2.5-7B replication

The same randomized, bounded protocol ran on Qwen2.5-7B revision
`d149729398750b98c0af14eb82c78cfe92750796`, cohort
`3acd7414cdb24b309640fabd2eb0dcb4`. A separate ten-trial no-fault cohort
completed first. All 25 holdout targets completed, and all ten CPU and ten
storage helper deliveries were independently confirmed. The storage helper
read 536,870,912 B in every treated trial. Its root-device sector counter
includes the simultaneous 15.23 GB target model read, so the helper's own
process `read_bytes` and completed byte count are the direct evidence of its
delivery. CPU helpers used 31.86/0.325/29.86–33.08 s CPU time
median/MAD/range.

Model-load time in seconds, median/MAD/range, was baseline
15.350/0.165/15.019–15.516; storage-only 15.532/0.074/15.156–15.624; CPU-only
22.790/0.071/22.240–23.526; combined 23.029/0.538/22.486–23.620; recovery
15.549/0.068/14.969–15.617. Paired CPU-minus-baseline was +7.333 s (MAD
0.112, range +7.221–+8.176), combined-minus-baseline +7.561 s (MAD 0.425,
range +7.136–+8.438), storage-minus-baseline +0.126 s (MAD 0.062, range
+0.064–+0.439), and recovery-minus-baseline +0.034 s (MAD 0.116, range
-0.311–+0.570). The CPU effect repeats in all five blocks. Storage shows a
small positive paired shift here; it is much smaller than the CPU effect.
The CPU helper increased process runnable-wait by 1.030 (MAD 0.148), while
system CPU PSI decreased by 0.232 (MAD 0.0059), so system-wide PSI again moved
opposite to injected CPU contention.

If the current CPU rule is recalibrated from the five baseline controls inside
this cohort, it returns a root-cause candidate for only one of five CPU-only
trials and two of five combined trials; the remaining injected conditions are
symptoms. This same-cohort result is exploratory, not held-out accuracy. It
shows the other failure mode: calibration on current controls reduces false
positives but system-wide PSI prevents adequate CPU localization.

Static calibration did not transport across time. Ten separate no-fault 7B
trials had model-load median 11.967 s and runnable-wait median 14.198; the
five held-out baselines were 15.350 s and 17.873. Frozen timing-only,
scheduler-threshold, and engine CPU rules each scored 10 TP, 15 FP, 0 TN, 0 FN
(precision 0.40, recall 1.0, F1 0.571, FPR 1.0). The engine called CPU a root
candidate in all 25 conditions, including every healthy baseline, storage-only,
and recovery trial. Top-1 localization across only CPU-helper positives is
therefore misleading. This is a second held-out failure, on a second model
size. The randomized paired effects establish repeatable treatment association
on these workloads, but the current static diagnostic engine is not reliable
under the observed calibration drift.

Persistent summary SHA-256 is
`213487744bce12e61c51886f07778f1a4843d08b704ec5cf7009d8682593b279`, paired
analysis SHA-256 is
`a48a593f0a5ad9cc35dd3ed13f2ab19960a4a3c30e385fda150e214486001032`, and
evaluation SHA-256 is
`985aa2819e89cdf564adb960d457c7ea90a160ec6b17d2851451429dc576a15d`. All
raw trial evidence is stored under `runs/combined-contention-7b/` on the
persistent research filesystem. Analysis metadata is generated using the
model identity and records that this paired analysis is exploratory rather
than a held-out accuracy estimate.

With the calibration-health gate, the 7B FPR also falls from 1.0 to 0 by
abstaining on all 25 trials, including every positive. Recall is 0 and
positive abstention 1.0. This is the same conservative coverage failure as
0.5B; the gate correctly reports that the old calibration is unusable, but it
does not localize a cause. The 7B evaluation hash above includes both ungated
and gated metrics.

## Prospective 0.5B calibration evaluation

After freezing the calibration-health gate and the control-only recalibration
comparison, a new randomized five-block cohort ran on Qwen2.5-0.5B as
`c19d91d67eff44cf96cee5562a8093bb`. All 25 targets completed; all ten CPU and
ten storage helper deliveries verified. The summary SHA-256 is
`30878cf42418d201b2e198b61068a1c426866697df747a6cf0118722af25d4bc`.

Model-load medians were 4.375 s baseline, 4.392 s storage, 4.974 s CPU,
5.010 s combined, and 4.365 s recovery. Paired CPU-minus-baseline was +0.596 s
(MAD 0.035, range +0.168–+0.643), combined-minus-baseline +0.617 s (MAD
0.033, range +0.441–+0.650), and storage-minus-baseline +0.007 s (MAD 0.037,
range -0.151–+0.045). Process runnable-wait rose by 2.443 under CPU treatment,
while system CPU PSI fell by 0.0219. CPU-associated load delay repeated in
all blocks; storage-only direct reads did not produce a consistent delay.

Against the frozen separate baseline, timing-only and the ungated engine each
scored 10 TP, 14 FP, 1 TN, 0 FN (F1 0.588, FPR 0.933). The scheduler threshold
scored 10 TP, 15 FP, 0 TN, 0 FN. The calibration-health gate correctly found
drift but abstained on all 25 trials (FPR 0, recall 0). This confirms the
gate's zero-coverage limitation on a fresh cohort.

Using the five randomized baseline conditions as a control-only calibration,
and scoring the other 20 fault/recovery trials, contemporaneous phase-timing
and the evidence engine both scored 10 TP, 0 FP, 10 TN, 0 FN. The engine's
top-1 localization was 1.0, but it matched timing-only exactly. This is a
control-based prospective treatment evaluation, not evidence that five online
calibration runs are operationally free. Across cohorts, control-only
calibration gave one fewer false positive than timing-only on the earlier 0.5B
holdout; on 7B, the engine recalled only 3/10 CPU treatments (F1 0.462) while
contemporaneous phase timing remained at 10/10 with no false positives. The
cross-model evidence does not show consistent incremental value from current
CPU subsystem corroboration.

Paired-analysis SHA-256 is
`09dd0f2c3bd15a0c220e4632cb607841664bb94536c2234843917de51779751f`; expanded
evaluation SHA-256 is
`3a11d51f6d0ca438a556c59ec255fbf94822f47841150e4d73c136f5f890e566`. Both
files and all raw trials remain in the cohort directory on persistent storage.

## Prospective 7B replication with frozen evaluation

We repeated the prospective five-block protocol on Qwen2.5-7B after freezing
the evaluator and current-control calibration method. Cohort
`518d0c52eaf74834b8c701876500f345` completed all 25 targets; independent
helper checks verified all ten CPU and ten storage treatments. Model-load
median/MAD/range (seconds) was 15.524/0.095/15.154–15.699 at baseline,
15.376/0.087/15.047–15.632 for storage, 23.377/0.051/21.228–23.764 for CPU,
23.527/0.040/23.388–23.637 combined, and 15.260/0.175/15.031–15.522 in
recovery. Paired CPU-minus-baseline was +7.939 s (MAD 0.126, range
+5.704–+8.224); combined-minus-baseline was +8.113 s (MAD 0.121, range
+7.824–+8.234); storage-minus-baseline was -0.107 s (MAD 0.140, range
-0.323–+0.108). These measurements confirm a repeatable CPU-associated
model-load delay in this cohort; storage contention did not show a consistent
increase.

The frozen external-calibration engine, phase timing, and scheduler comparator
each had 10 TP, 15 FP, 0 TN, and 0 FN. The calibration-health gate abstained
on all 25 trials. With the five randomized baseline controls used for
calibration and the other 20 trials scored, phase timing produced 10 TP, 0 FP,
10 TN, 0 FN (F1 1.0, FPR 0); the evidence engine produced 9 TP, 0 FP, 10 TN,
1 FN (F1 0.947, FPR 0, top-1 0.9, abstention 0.55). Its block-bootstrap 95%
intervals were recall [0.7, 1.0] and F1 [0.824, 1.0]. This prospective result
improves on the earlier 7B control-calibrated engine's 3/10 recall, but still
does not beat the phase-only baseline. Five known healthy calibration runs
remain an experimental cost and the evaluation does not establish an online
policy.

Summary SHA-256: `2569a91eb1624262640fcc9879aaf87f4f52983f2917377f13d61b5ebfa59ee2`;
paired-analysis SHA-256: `754b8ad13130cbb952f11957426b8e0cbedd80273281dbba772fe547623a4cc4`;
evaluation SHA-256: `93cdfcaac36476fa69dd6fb6e16f3e5c1bac89f3786ed11f376fb5c519cc73a0`.
All three hashes match sidecars in the cohort directory on persistent storage.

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
