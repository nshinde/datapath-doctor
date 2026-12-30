# Research progress

Last updated: 2026-12-30 UTC. Active branch: `research/inference-diagnostics`.
No allocation extension, additional provisioning, merge, or paper submission
has been performed.

## 2026-12-30 termination-preparation and offline checkpoint

- The current A100 remains reachable through the trusted SSH key. The
  persistent filesystem is mounted at `/lambda/nfs/datapath-doctor-research`.
  The GPU reported 0% utilization and 0 MiB use before backup; no model,
  vLLM, video, or calibration workload was active.
- Audited all 1,023 experiment manifests under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29`. All 1,023 pass
  schema/semantic checks and all 2,608 distinct referenced artifacts match
  their declared SHA-256 values (10,323,289 bytes checked). Audit report SHA256:
  `b78e46cf509fe4f04c96aac533d7c821e9c8ac7876a82969930dd4fde76bb866`.
- One earlier failed vLLM attempt had an obsolete artifact role that was not
  accepted by the current schema. The original manifest was preserved as
  `manifest.before-schema-role-fix.json`; only that metadata role was changed
  to `other` in `manifest.json`, with original and corrected hashes recorded
  in `manifest-role-repair.txt`. The failed server run remains a failed run.
- Persistent storage already contains the 28 GiB public-model tree, the 438
  MiB research Python environment, and the isolated 9.6 GiB vLLM environment.
  A pre-termination backup copied the 18 GiB temporary model staging tree
  (including its 256 MiB unique input payload), the complete 2.2 GiB
  `/home/ubuntu/.cache` tree, environment freezes, lock file, environment
  manifest, and audit report to
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/backups/pretermination-2026-12-30/`.
  Both temporary Qwen model copies passed their recorded SHA-256 checks.
  `BACKUP-SHA256SUMS` covers the backup files; its own SHA256 is
  `7f0011eb7c2439e42636554fc35bb902c60c791401b696c43b9c52c88c60cda0`.
- Copied four complete adaptive-calibration development/held-out cohorts, both
  complete vLLM run directories (including unsuccessful attempts), the
  environment manifests, lock file, audit report, and backup checksum index
  to the Mac at `research_artifacts/local-only/a100-2026-12-30/`. All 203
  copied run manifests validate locally. A 684-file SHA-256 inventory is
  `LOCAL-COPY-SHA256SUMS` (inventory SHA256
  `6adb5b523b8888531ed6361185219045cd2567e5b4cf33dd94bfd629011474a7`). This
  local-only directory is ignored by Git and remains available for offline
  analysis.
- Re-ran the chronological adaptive evaluator locally from the copied raw
  cohorts. Both 0.5B and 7B outputs matched the archived GPU evaluation across
  all methods, paired effects, fault-delivery counts, and source-summary
  hashes. Recomputed JSON hashes exactly match the persistent values:
  0.5B `7d5a766aaae221c67a74ee9147fce1460ca85dad7542514d4a6b64fc1830818a`,
  7B `e236eb1d1c89cf0a7005ecf1afc3a5c65b96a78245f6774e082abeb347c146c4`.
- The offline replay exposed absolute A100 run paths in cohort summaries.
  Added `resolve_run_directory` to use a relocated cohort's unchanged trial
  directory basename when the recorded absolute path is unavailable. The
  evaluator now replays copied cohorts without editing their raw data or
  manifests. Added two regression tests. `DISTRIBUTED_EXPERIMENT_FRAMEWORK.md`
  records a future multi-GPU/multi-node design only; it is not an implemented
  or evaluated distributed runner.
- The offline cohort relocation tests pass. Full local regression: 251 passed,
  2 optional skips. Full A100 regression after syncing the portability fix:
  253 passed. The moved datasets were replayed locally and produced byte-for-
  byte matching evaluation JSON hashes. Final A100 check: 0% GPU utilization,
  0 MiB GPU memory, no compute-app PIDs, and no matching research processes.
  The local branch is clean and matches GitHub at `6f925bb`. Verdict:
  **SAFE TO TERMINATE the instance; do not delete the persistent filesystem.**

## 2026-12-30 A100 and serving checkpoint

- The user verified/trusted the current A100 SSH host key. The existing instance
  at `ubuntu@129.146.165.113` is reachable; after vLLM work, `nvidia-smi`
  reported 0% utilization and 0 MiB used, with no serving process remaining.
- Added a chronological evaluation of exact-context healthy-probe calibration.
  Fresh 25-trial randomized cohorts used five blocks of baseline, CPU,
  storage, combined CPU/storage, and recovery for Qwen2.5-0.5B and 7B.
  Independently instrumented helper counters confirmed all 15 CPU-, storage-,
  and combined-treatment starts delivered in each held-out cohort. Delivery
  does not by itself prove performance impact.
- On the 0.5B held-out cohort, phase-only, frozen engine and online engine
  scored respectively 1/0/15/9, 1/0/15/9, and 4/0/15/6 (TP/FP/TN/FN).
  Their F1 scores were 0.182, 0.182, and 0.571; online precision was 1.0,
  recall 0.4, and FPR 0.0. The development scheduler threshold reached F1
  0.947 and recall 0.9. Five-block bootstrap 95% intervals for online recall
  and F1 were [0.1, 0.8] and [0.182, 0.889].
- On the 7B held-out cohort, phase timing scored 10/1/14/0 (F1 0.952, FPR
  0.067); frozen and online engines scored 3/0/15/7 and 5/0/15/5 (F1 0.462
  and 0.667, both FPR 0). The development scheduler threshold reached recall
  1.0 but had FPR 0.667. Five-block online-engine bootstrap 95% intervals
  were [0.2, 0.8] for recall and [0.333, 0.889] for F1. Across both sizes the
  engine failed to outperform the best simpler comparator consistently. These
  are narrow randomized cohorts, not evidence of general diagnostic accuracy.
- Paired model-load effects (five randomized blocks; median and block-bootstrap
  95% interval) were 0.5B: CPU +0.589 s [0.225, 1.309], combined +0.531 s
  [0.035, 0.991], storage +0.038 s [-0.084, 0.339], recovery +0.037 s
  [-0.071, 0.353]. For 7B they were CPU +7.834 s [7.470, 9.685], combined
  +7.905 s [7.139, 8.248], storage +0.115 s [-0.031, 1.424], recovery
  +0.035 s [-0.465, 0.448]. The storage intervals overlap zero; do not claim
  a demonstrated storage impact from these cohorts.
- Adaptation is strictly chronological: a held-out baseline is diagnosed
  before its healthy attestation can update the profile. The evaluator rejects
  incomplete or checksum-invalid parent and child manifests. Raw cohorts and
  evaluation JSON remain on persistent storage. Evaluation JSON SHA-256:
  0.5B `7d5a766aaae221c67a74ee9147fce1460ca85dad7542514d4a6b64fc1830818a`;
  7B `e236eb1d1c89cf0a7005ecf1afc3a5c65b96a78245f6774e082abeb347c146c4`.
- Installed vLLM 0.9.2 in an isolated persistent environment after preserving
  failed dependency combinations and startup attempts. Successful localhost
  serving cohorts completed 25/25 requests each (five singleton groups and
  five concurrent four-request bursts) for both models. 0.5B readiness was
  126.955 s; singleton/burst median TTFT was 6.368/12.850 ms and throughput
  190.29/638.89 tokens/s. 7B readiness was 132.930 s; singleton/burst median
  TTFT was 15.586/31.476 ms and throughput 72.89/264.02 tokens/s. Five-block
  paired burst-minus-single median TTFT changes were +6.382 ms [6.257, 8.268]
  for 0.5B and +15.859 ms [14.817, 16.269] for 7B. These localhost cohorts
  show a concurrent-load tradeoff, not production network or fleet behavior.
  Queue-wait counters were only sampled at group boundaries and showed zero
  waiting gauges; transient peaks may be missed. SSE chunk gaps are not exact
  token latency. Final raw/analysis/manifest SHA-256 values are 0.5B:
  `fbe0cd39c389ed296dae3d9c11bd9fcaa6327a5c838fcead52feb19cb6068a9b`,
  `85ab725edf059c91f3bcba0a9223dd82217e43768b6cc63631165f27d6a3ffdd`,
  `91e67a8ea21e0dda1a5ce1788365077b0914ccf805dd45063c7ab7543fd39e87`;
  7B: `ff0bf2e6b0bc8483712df813a51e590a1db49c8db715257f5c993dbb929c2eca`,
  `2b3f64317c4ee66f735a30ee3e3661cce46eb5e310273655b5d21d5bd9ae40ba`,
  `1caea5622a5fd2d4d76ea9e9f8b46b1fdbe653c2406b9060c74432cddbf629d5`.
- Added `analyze_vllm_serving_cohort.py` and regression coverage. The complete
  local suite reports 249 passed and 2 skipped; the A100 suite after syncing
  the analyzer and its test reports 251 passed with optional tests enabled.
  Analyzer, tests, paper results and documentation are committed and pushed as
  `360fa8c` on `research/inference-diagnostics`.
- Paper sections now need the new held-out calibration and vLLM results. Local
  LaTeX compilation and PDF review remain pending; no compiler was installed
  successfully. Full system overhead, fault-onset-to-alert latency, repeated
  video evaluation and broader held-out fault coverage remain incomplete.
- No GPU allocation extension, instance termination, merge or paper submission
  was performed.

## 2026-12-30 checkpoint

- Added `datapath_doctor.inference_calibration.WorkloadCalibrationBank` with
  exact workload/host/software context keys, healthy-probe-only updates,
  chronological and duplicate checks, a bounded rolling window, profile age
  expiry, generic median/MAD fitting, and explicit abstention when no fresh
  matching profile exists. Existing training diagnostic APIs are unchanged.
- Added five calibration unit tests and documented the API and evaluation
  limits in `INFERENCE_DIAGNOSTICS.md`. Full local suite: 240 passed, 2
  skipped (optional torch-dependent tests); no A100 test was possible during
  this checkpoint.
- This feature has not been evaluated on held-out GPU trials. The interface
  relies on an independent caller's healthy-probe attestation, does not
  establish that attestation's quality, and deliberately refuses cross-model,
  host, runtime, or workload-shape transfer. Calibration collection cost and
  full-system overhead remain open measurements.
- A fresh SSH attempt to the existing A100 failed host-key verification. The
  host previously reported ED25519 fingerprint
  `SHA256:a07eeHK/bDA8XL8QFYISBBMF6F0B+6M5kR4h6JQggq8`; it now reports
  `SHA256:NLF5kvDaq0xOBgemmjjA19D8Xjg15HGM0RkrTf3AdSk`. No SSH trust setting
  was changed and no remote command was run. GPU experiments, process-state
  verification, and the A100 regression suite are blocked pending independent
  fingerprint verification.
- Manuscript compilation remains pending. Installing Tectonic through Homebrew
  triggered a source build of Python 3.15 with no visible progress for several
  minutes; that build was interrupted before installation. No PDF was compiled
  or reviewed, and no manuscript claims were changed. No new GPU allocation or
  experiment time was consumed.

## Completed

- Audited the branch, charter, restart record, existing runner, comparator,
  instrumentation, README and paper outline. The checkout started clean at
  `42002238922a20a6d6398e72ccaa293da0ee3947`.
- Verified SSH to the user-authorized A100 instance and captured its environment
  to `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/environment-manifest.txt`.
  It is a KVM Ubuntu 24.04.5 guest with a single A100-SXM4-40GB (driver
  580.105.08, CUDA runtime reported by the driver 13.0), PyTorch 2.7.0/CUDA
  12.8, a 30-vCPU AMD EPYC 7J13 guest view, one guest-visible NUMA node, a
  ConnectX virtual function, a PCIe 4.0 x16 GPU link, root ext4 storage and a
  persistent `virtiofs` mount. This host cannot test multi-NUMA placement or
  establish native NFS/RDMA behavior.
- Ran regression tests. Local: `124 passed, 2 skipped` after installing the
  declared research dependency. On the GPU host: `126 passed`; its installed
  PyTorch and safetensors enabled the two optional tests skipped locally. The
  first host pytest invocation loaded an incompatible system `libtmux` plugin;
  rerunning with plugin autoload disabled passed.
- Completed five fresh-process GPU weight-loading baseline trials (I01 pilot)
  for public Apache-2.0 `Qwen/Qwen2.5-0.5B`, immutable revision
  `060db6499f32faf8b98477b0a26969ef7d8b9987`. The 988,097,824-byte
  `model.safetensors` SHA-256 is
  `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`.
  All five run manifests and raw artifacts passed checksum and semantic
  validation. The cache condition is `unknown`; no cache manipulation or fault
  injection occurred.
- Initial descriptive phase statistics (n=5, median / MAD / min–max):
  storage read 1.247329 / 0.004281 / 1.241799–1.257409 s; CPU deserialize
  0.657029 / 0.001664 / 0.649447–0.658962 s; CUDA initialize 0.020933 /
  0.000049 / 0.020649–0.022512 s; host-to-device including completion wait
  0.073079 / 0.001274 / 0.071701–0.079650 s. These are software wall-clock
  measurements, not hardware counters. Successful CUDA synchronization was
  recorded; there was no independent physical-transfer counter.
- Persistent raw data and summary are in
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/qwen-0.5b-baseline/`.
  Model bytes are in the sibling `models/Qwen2.5-0.5B/` directory. No model
  weights or raw trial data were added to Git.

## Failures and limitations

- The first local test run lacked `jsonschema[format]` (10 evidence-analysis
  failures, 102 passes, 3 skips); installing the declared dependency resolved
  those failures.
- The first host test invocation failed during third-party pytest plugin
  loading, before tests ran. Plugin autoload was disabled; all 126 tests then
  passed.
- For a planned ext4-versus-virtiofs comparison, made an identical 0.5B shard
  copy on guest ext4 and calibrated Linux `mincore`. It reports 100% resident
  pages for ext4 before and after a full file read, but 0% for the virtiofs
  path both before and after its full read. This demonstrates that the guest
  mincore observation does not expose usable page residency for this attached
  mount. Do not label it cold from that zero or compare the paths as matched
  cache conditions. No cache eviction or contention was used.
- An initial isolated-venv install attempted to resolve a new 547 MB PyTorch
  wheel despite the host's working CUDA PyTorch. It was interrupted before the
  wheel installed. The environment was rebuilt with system site packages and
  only the missing research/test dependencies installed.
- The benchmark covers one safetensors shard and its explicit read, CPU
  deserialization, CUDA initialization and synchronized host-to-device copy.
  It does not cover full model construction, tokenizer loading, warmup,
  first-token latency, compile cache, session concurrency, snapshots, or
  diagnosis accuracy. Repeated reads may have benefited from cache; cache state
  was not independently checked. A single guest NUMA node and virtualized
  storage/network limit topology claims.

## In progress

- The user explicitly authorized bounded fault experiments. The CPU-contention
  pilot completed five balanced baseline/fault/recovery blocks during public
  Qwen2.5-0.5B startup, pinning the target to the same two guest CPUs in every
  condition and adding one nice-10 helper on one target CPU only in fault
  trials. All 15 target runs completed under the 30-second per-process cap.
  Fault helpers consumed median 0.976 CPU (MAD 0.0078, range 0.968–0.986 of
  one core), independently confirming an active contender. Model-load median /
  MAD / min–max was 4.0635 / 0.0258 / 4.0343–4.0899 s baseline, 4.3221 /
  0.0333 / 4.2887–4.4792 s fault, and 4.0894 / 0.0239 / 4.0650–4.1274 s
  recovery. Every block's fault trial was slower than its paired baseline;
  paired fault-minus-baseline median was 0.2787 s (MAD 0.0465, range
  0.2322–0.4157 s). Recovery overlaps the baseline range. This is evidence
  that the injected contender affected the full model-load phase on this
  configuration; it does not isolate deserialization, and unknown ext4 cache
  state is a limitation. It is a development pilot, not held-out diagnostic
  accuracy. Validated raw artifacts are under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cpu-contention/90893a92f2ee4d6a91e4e2c353fa1e92/`.
- The first cohort attempt is also retained under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cpu-contention/80d03ce2416240b4bc46d4e7ac72afe0/`.
  Its first fault trial confirmed the helper was active, but the following
  recovery manifest failed semantic validation due an incorrect authorization
  value for disabled fault metadata. It stopped before further trials and is
  excluded from the completed cohort. The schema fix has a regression test.
- Repeated the CPU cohort after adding model-load-aligned task I/O and system
  CPU PSI snapshots. All 15 runs completed. Paired fault-minus-baseline
  model-load difference median was 0.3486 s (MAD 0.0757, range 0.0515–0.4243
  s); helper use again verified about 0.983 of one CPU. CPU PSI fractions
  overlapped and did not increase under fault (baseline median 0.1267, fault
  0.1188, recovery 0.1286). The inference prototype labeled all five injected
  faults `symptom / insufficient` and emitted no CPU root-cause candidate.
  This is an observed localization miss for system-wide PSI on a 30-vCPU
  guest, not a false-negative rate. Process `read_bytes` was zero over these
  model-load phases. The result motivates narrower per-cgroup or per-CPU
  run-queue telemetry before any CPU-cause claim. Full artifacts and analysis
  are under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cpu-contention-aligned/a31d476e07c24527b17fff97510bd533/`.
- Completed five balanced baseline/fault/recovery blocks for a 25 ms
  application sleep before each 8 MiB chunk read of the pinned 988,097,824 B
  Qwen2.5-0.5B file on guest ext4. All 15 runs completed with identical
  chunking and a 30-second cap. Fault runs independently recorded 118 sleeps,
  requested total 2.9500 s and realized median 2.9592 s (MAD 0.00002 s,
  range 2.95917–2.95954 s). Storage-read median / MAD / min–max was 1.800 /
  0.068 / 1.731–1.892 s baseline, 4.776 / 0.013 / 4.764–4.928 s fault,
  and 1.842 / 0.049 / 1.794–1.921 s recovery. Paired fault-minus-baseline
  median was 2.995 s (MAD 0.073, range 2.889–3.128 s); recovery-minus-
  baseline range includes zero. Cache state remains unknown. The shift is
  consistent with the injected application sleep, not evidence of network or
  remote-storage behavior. Raw cohort is under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/read-delay/c2d3f992dea240e9b37fb98753ab1dc7/`.
- The first launch attempt failed before any trial because direct script
  execution could not resolve an import from the experiment namespace. No
  model read or perturbation occurred. The helper functions are now local to
  the runner, with a direct-script invocation test; the failed launch is
  recorded here and the retry will use a new cohort directory.

- Storage observability calibration is implemented by
  `experiments/research/cache_calibration.py` and documented in
  `STORAGE_OBSERVABILITY.md`. The A100 guest exposes the persistent path as
  virtiofs (`rw,nosuid,nodev,relatime`) and `/home/ubuntu/inference-research`
  on root ext4 (`rw,relatime,discard,errors=remount-ro,commit=30`). PSI and
  task `/proc/self/io` are readable. Trace event enumeration was unavailable
  at the checked tracefs paths, `/sys/fs/fuse/connections` is empty, and no
  guest block counters are associated with virtiofs. This makes request
  latency and physical attached-storage fetch unsupported by guest telemetry.
- A non-disruptive, 256 MiB dedicated-file calibration completed at
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cache-calibration/f84ef7b53d9a488c806b92ffe44ed99e/`.
  On local ext4, per-file `POSIX_FADV_DONTNEED` resulted in 0/65,536 resident
  pages; the following read returned 256 MiB, raised task `read_bytes` by
  256 MiB and mincore to 65,536/65,536. A subsequent read saw all pages
  resident and zero `read_bytes`. Both guest cache conditions are verified
  for this isolated file and run. On virtiofs, `rchar` increased by 256 MiB
  for each read, while `read_bytes` remained zero, mincore remained zero,
  and guest block counters were unavailable. Both attached cache states are
  `unknown`; first and primed read times (2.222 s and 0.137 s) are recorded
  only with unknown cache state. No matched-cache local/attached comparison
  or storage bottleneck conclusion is supported. Calibration and signal
  tests passed; the A100 suite passed 143 tests.
- Requested explicit authorization for a bounded fault-injection pilot.
  Until a reply, no storage/CPU/memory/GPU contention or application delay
  injection will run. The proposed resource limits and cleanup are in the
  pending authorization request.
- Added `inference_diagnostics.py`, a baseline-relative prototype with
  explicit observed/missing/unsupported signals, robust median/MAD bands,
  evidence-backed root-cause candidates, contributing factors, lifecycle
  symptoms and abstention. Unit tests cover calibration, corroboration,
  unsupported virtiofs telemetry and symptom-only outcomes. It has not been
  connected to aligned live telemetry or evaluated against fault labels.
- Extended Qwen startup records with CUDA-event intervals for device transfer,
  warmup and first-token work, and a readiness timestamp after synchronized
  warmup. Extended CogVideoX records with CUDA-event intervals for transfer
  and generation, plus readiness and generation-start timestamps. Host phase
  timing remains separate from event interval and completion wait. Runner
  software workflow tests pass. One instrumented Qwen2.5-0.5B run succeeded:
  device event intervals were 0.103727 s (transfer), 0.331458 s (warmup) and
  0.019829 s (first token); end-to-end first-token wall time was 0.020225 s,
  readiness elapsed time was 12.351 s, and peak allocated memory was
  1,006,013,440 B. Raw artifacts are under
  `runs/qwen-0.5b-instrumented/cffd76b503f14bcaa9aabe21de834963/`.
- Repeated CogVideoX-2B once with the instrumented runner, matching the prior
  49-frame/50-step/seed-42 configuration. It completed with CUDA-event
  transfer interval 7.257 s, generation interval 85.043 s, model-ready elapsed
  time 23.832 s, and peak allocated memory 19,786,439,680 B. It wrote a
  419,799-byte, 49-frame MP4. Raw evidence is under
  `runs/cogvideox-2b-instrumented/968a0c2bac584fc28974f7afd5883214/`.
  These are single instrumentation observations, not repeated cohorts or
  diagnostic results; cache state remains unknown.
- Verified the first related-work set against primary pages and added a
  LaTeX working manuscript at `paper/datapath-doctor.tex` plus analysis in
  `paper/OUTLINE.md`. TELLER (ASE 2026, DOI 10.1145/3832783.3837440) is direct,
  close prior work in cross-layer LLM inference RCA using NVTX/CUPTI traces,
  service logs and per-request structure. This rules out a broad novelty claim
  for cross-layer inference diagnosis. The remaining candidate distinction is
  controlled and independently verified localization of model startup/data
  movement plus explicit abstention for unsupported infrastructure telemetry;
  it remains unproven and requires a systematic literature review and held-out
  intervention data. The local environment has no detected LaTeX compiler, so
  the manuscript source is not yet PDF-compiled.

- The baseline-only, checksum-validating cohort summary API is committed as
  `8a92533` and pushed to the research branch. Its local regression suite gave
  126 passed, 2 skipped; the GPU-host suite gave 128 passed. The updated CLI
  regenerated the five-run summary from the persistent raw manifests with
  matching statistics.
- Installed Transformers 4.57.6 in the isolated host environment and fetched
  the Qwen tokenizer/config files at the pinned revision. Full model startup
  and first-token measurement have not yet run.
- Added `run_model_startup.py` with checksum-captured local model inventory,
  CPU load, CUDA initialization, synchronized device transfer, warmup and a
  one-token request. A fake-framework software workflow test verifies the
  recorded evidence without claiming GPU performance. Added the runner's
  measurement boundary to `MODEL_STARTUP.md`. Commit `ecd4210` passed 133
  tests on the GPU host.
- Completed five fresh-process full Qwen2.5-0.5B startup trials at the same
  revision and dtype. Every run returned one generated token and recorded
  1,006,013,440 bytes peak allocated GPU memory. Median / MAD / min–max:
  tokenizer load 0.307688 / 0.002317 / 0.305372–0.455555 s; CPU model load
  4.202280 / 0.057639 / 4.134417–6.609711 s; CUDA initialization 0.025446 /
  0.000163 / 0.025155–0.025611 s; synchronized model transfer 0.261626 /
  0.002513 / 0.259113–0.267008 s; warmup 0.320958 / 0.014084 /
  0.305197–0.487916 s; measured first-token generation 0.019869 / 0.000146 /
  0.019724–0.020275 s; end-to-end first token after warmup 0.020228 /
  0.000142 / 0.020086–0.020636 s. Cache state remains unknown. The first run
  is slower in tokenizer, model loading and warmup, which is preserved in the
  ranges; no cache-state cause is inferred.
- Raw startup records are in
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/qwen-0.5b-startup/`.
  The validated five-run summary is `startup-summary.json` in that directory.
  The per-run inventory hash for `model.safetensors` matches the previously
  recorded checkpoint digest.
- Added and committed `model_startup_analysis.py`. The GPU-host regression
  suite passed 133 tests, and the committed CLI validated all five startup
  manifests, raw checksums, phase sequences, model file hashes and matching
  configuration before reproducing the recorded medians, MADs and ranges.
- Completed the same five-run startup/first-token baseline with public
  Apache-2.0 Qwen2.5-7B at revision
  `d149729398750b98c0af14eb82c78cfe92750796` (four shards, 15,231,271,888
  bytes), Transformers 4.57.6, FP16, on the same A100. All five runs returned
  one token; peak allocated GPU memory was 15,286,414,336 bytes each. The
  verified CLI cohort summary is at
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/qwen-7b-startup/startup-summary.json`.
  Median / MAD / min–max: tokenizer load 0.309037 / 0.002481 /
  0.306556–0.384080 s; CPU model load 10.473760 / 0.015918 /
  10.457842–31.178184 s; CUDA initialization 0.025354 / 0.000062 /
  0.025161–0.025416 s; synchronized model transfer 2.385181 / 0.008658 /
  2.321522–2.415508 s; warmup 0.232758 / 0.004437 / 0.228321–0.240935 s;
  end-to-end first token after warmup 0.024644 / 0.000271 /
  0.024373–0.025344 s. The 31.18 s model-load maximum remains included;
  cache state is unknown and no cause is assigned.
- Began video workload feasibility. Upstream model metadata identifies public
  Apache-2.0 CogVideoX-2B, revision
  `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`. Pinned model components are on
  the persistent filesystem. The isolated environment uses Diffusers 0.37.1,
  Accelerate 1.16.0, SentencePiece 0.2.3 and imageio-ffmpeg, with the existing
  host PyTorch. The committed `run_video_generation.py` runner passed the host
  suite (139 passed). Its first GPU attempt failed during pipeline load because
  SentencePiece was missing. That failed run is preserved at
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cogvideox-2b/b77802a9ad34407a9e59122effd5fe60/`.
  Installing SentencePiece resolved the tokenizer placeholder; a separate
  CPU-only pipeline-load check then loaded all components. One successful full
  GPU generation completed 49 frames in 50 steps. Measured pipeline load was
  2.072 s, transfer plus completion wait 67.824 s, generation plus completion
  wait 85.227 s, and MP4 encoding 1.261 s. Peak allocated GPU memory was
  19,784,375,808 bytes. The MP4 is 419,799 bytes with SHA-256
  `5193ec2d0012a0aa979f54d6433d829538688ac7d34e3b3892141a0645d61d80`.
  Its raw record and generated video are in
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cogvideox-2b/826923b4ce6b4cd780ee42e6853549e5/`.
  This is one feasibility observation. Model loading followed a separate CPU
  load check, so cache residency is unknown; no cause is assigned to the long
  transfer interval.

## Next steps

The primary bounded fault families now have completed cohorts: local storage
contention and application read delay, CPU contention, 0.5B/7B memory pressure,
pageable/pinned H2D, host-side delay, inference queueing, and combined CPU plus
storage. CogVideoX-2B has repeated generation trials; compile-cache runs cover
both Qwen sizes. All code regression tests pass on the A100. Remaining work is
broader independent validation, online serving generalization, full engine
cost/detection-latency measurement, and paper review. Guest-side attached
virtiofs cache/request attribution, multi-NUMA experiments, and CUDA
checkpoint/restore remain unsupported or unavailable on this instance.

## Continued bounded fault experiments

- The A100 remains available within the existing allocation; no extension or
  provisioning was requested. The host was checked read-only before continuing:
  NVIDIA A100-SXM4-40GB, 0 MiB used, 0% GPU utilization. The prior H2D cohort
  `73ed0eb1cb7d42b38c8cad0a55b47e37` completed all 20 transfer copies. Its
  pageable, pinned, host-delay and recovery distributions and limitations are
  recorded in `H2D_TRANSFER.md`; it does not establish physical PCIe fault
  localization.
- The storage-contention runner and experiment plan were committed and pushed.
  uses aligned, paced `O_DIRECT` reads from the dedicated payload, with helper
  `/proc/PID/io` and `/sys/dev/block/253:1/stat` as independent delivery
  signals. A separate 4 MiB calibration read produced 4,194,304 process
  `read_bytes`, 8,192 device sectors and 8 device read requests. After adding
  the rewind regression test, the full local and A100 suites pass (171 passed,
  2 skipped each). The approved corrected storage pilot completed two balanced
  blocks; both fault helpers delivered exactly 512 MiB and were independently
  verified by process I/O and device sector counters. Model-load medians/MADs/
  ranges were baseline 4.0841/0.0229/4.0612–4.1069 s, fault
  4.0891/0.0122/4.0769–4.1013 s, recovery 4.0734/0.0108/4.0626–4.0842 s.
  Paired fault-minus-baseline differences were +0.0401 and -0.0300 s. Both
  fault-phase model-load process `read_bytes` deltas were zero; system CPU PSI
  fractions were 0.1278 and 0.1280. Direct contention was delivered to
  `/dev/vda1`, but no consistent startup slowdown was observed. The small
  sample does not support a storage root-cause diagnosis. Full details and
  limitations are in `STORAGE_CONTENTION.md`; raw files remain in the
  persistent filesystem under `runs/storage-contention/5bab3d1c919f465fb72def7bafb0506d/`.
- Preserved failures include two setup attempts that stopped before fault
  injection (temporary test interpreter lacked Transformers; resolving the
  model venv symlink bypassed its packages) and a five-block helper attempt
  that read only one 256 MiB pass before EOF. That unsuccessful cohort remains
  at `runs/storage-contention/f9b25f3e164a46819c3f371160acf4b9/`; it is
  excluded from successful pilot statistics. Total direct-read traffic across
  attempts stayed below the approved 2.5 GiB maximum.
- Final storage audit: 146/146 persistent-run manifests validate against the
  experiment schema, and all 333 manifest-referenced artifacts match their
  SHA-256 values. The earlier CPU manifest with an invalid disabled-fault
  authorization was preserved as `manifest.original-before-metadata-repair.json`;
  only that metadata field was corrected, with the run status and raw data
  unchanged. The repair note includes the original manifest digest.
- Backup check: all three pinned model trees and the inference `.venv` already
  reside on the attached persistent filesystem. `environment-manifest.json`
  inventories the 22 Qwen2.5-0.5B files (999,587,001 bytes), 34 Qwen2.5-7B
  files (15,242,789,214 bytes), 43 CogVideoX-2B files (13,775,529,354 bytes),
  pinned revisions and 360 installed package versions. The local-ext4
  contention payload was copied to `repro-inputs/storage-contention/payload.bin`
  and verified against the source (SHA-256
  `340ef1801b8b674a4f84f65e5536f02c743894899a9d7a9e5af08ed6c428865d`). The
  pushed source snapshot is at `source/datapath-doctor-dbcd5b1.tar` (SHA-256
  `3a359094d3ab4a861b925ae11c796046f68598357497273b5a10a363ce4ea8a8`); three
  temporary model metadata records were also copied to persistent storage.
- After backup, the A100 reports 0 MiB used and 0% utilization, and no
  experiment runner remains active. The storage results and audit updates are
  pushed to `research/inference-diagnostics`. Lambda Cloud API termination
  access is unavailable in this session (no termination tool/client or
  configured API credential was found), so the instance has not been
  terminated.
- The A100 is idle after the storage cohort. Memory pressure, application-level
  inference queueing and combined bottleneck experiments remain outstanding;
  repeated CogVideoX inference and held-out diagnostic evaluation also remain
  incomplete. The approved storage pilot does not complete the full research
  evaluation. Do not report the research GPU plan as complete.

## Replacement A100 continuation (2026-12-29)

This section records the replacement instance's continuation and supersedes
the earlier "idle after storage" checkpoint below. At the current committed
source revision, local tests pass 187 with 2 skips and the A100 suite passes
189; the instance remains available and is not being terminated.

- Repeated the storage-contention experiment in five balanced blocks with
  file-scoped `POSIX_FADV_DONTNEED` on the model weights before each trial.
  Task `read_bytes` confirmed that each model-load phase read the full
  988,097,824-byte shard (988,098,560 bytes observed) in all 15 trials. The
  five 512 MiB direct-read fault helpers were independently verified by process
  I/O and block sectors. Startup medians/MAD/ranges were 4.3920/0.0234/
  4.3432–4.5570 s baseline, 4.3803/0.0263/4.3270–4.4296 s fault, and
  4.3836/0.0236/4.3599–4.4220 s recovery. Paired fault-minus-baseline median
  was -0.0416 s (MAD 0.0791, range -0.1767–+0.0507); no consistent slowdown
  or storage root cause is supported. Details and the checked analysis digest
  are in `STORAGE_CONTENTION.md`; raw cohort is under persistent
  `runs/storage-contention/b3a94cae9cb84b208e3e609b197c15ac/`.
- Ran five balanced 4 GiB process-local allocation blocks. Helper RSS, session
  cgroup `memory.current`, and host `MemAvailable` independently confirmed
  delivery near 4 GiB. Cgroup and system PSI remained zero and memory events
  did not change because the guest had about 223 GiB available and no cgroup
  memory limit. Startup paired fault-minus-baseline median was -0.0340 s (MAD
  0.0272, range -0.1287–+0.0675); this is allocation without observed memory
  pressure, not a memory-pressure fault or diagnosis. Full results and digest
  are in `MEMORY_ALLOCATION.md`; raw cohort is under persistent
  `runs/memory-allocation/1b67997eaeb445f085fb75cca117b0ff/`.
- The first storage run on the replacement instance retained an outer
  supervisor timeout after its baseline child had completed; a later bounded
  retry completed. The memory runner's first launch failed at Python import
  setup before allocation; the corrected invocation completed. Both failures
  remain preserved and are excluded from successful cohort statistics.
- At code revision `d3d40ab`, regression suites passed on A100 (183 passed)
  and locally (181 passed, 2 skipped). Re-run after the current documentation
  update and subsequent queueing implementation. Queueing, combined
  bottlenecks, repeated video generation, held-out diagnostic metrics and
  instrumentation overhead remain outstanding; the research evaluation is
  incomplete.
- Added a bounded two-client FIFO queue runner, then fixed and regression-tested
  synchronization and overlap telemetry before using the primary cohort. The
  A100 final-code suite passed 187 tests. Five balanced Qwen2.5-0.5B blocks
  completed all 15 trials and 30 requests. Baseline, burst and recovery
  queue-wait median/MAD/ranges were respectively 77/11/37–93 microseconds,
  9.604/9.563/0.037–20.084 ms, and 71/15/39–120 microseconds. Every burst
  block independently showed one later request arriving while an earlier
  request was in flight; baseline and recovery had no overlap. CUDA event
  execution remained near 19 ms in all conditions, so this localizes the added
  latency to application FIFO queueing rather than slower device execution.
  Primary artifacts are under persistent
  `runs/inference-queue/daab2e1e7b3a474db33b5adbb96d1f3d/`; raw SHA-256 is
  `8f7d103fc0179e1966ca01fe4aa2e3a6af07b0cb5ce20c695f6e0e10f5be3586`.
  A first corrected-code launch failed before trials from a stale barrier
  reference and is preserved. A preceding completed run's racy queue-depth
  field is explicitly excluded from primary inference. Added a validating
  paired-block analyzer. The final A100 suite passed 188 tests, and the
  analyzer validated the manifest, request records and raw SHA-256. Paired
  burst-minus-baseline queue wait was +9.617 ms (MAD 0.087 ms, range
  +9.531–+9.984 ms); paired CUDA event difference was +0.050 ms (MAD
  0.039 ms, range -0.233–+0.155 ms). Recovery-minus-baseline queue wait was
  +0.003 ms (MAD 0.011 ms, range -0.017–+0.022 ms). The checked analysis JSON
  SHA-256 is `4071f84e3ce95e5d68d7382736e6ba0d7f666691196e4fcd77e8619286f05d3e`.
- Repeated the same queue protocol on Qwen2.5-7B after staging the pinned 34
  files on guest ext4 and matching all source/destination SHA-256 values. All
  15 trials and 30 requests completed. Paired burst-minus-baseline queue wait
  was +11.853 ms (MAD 0.116 ms, range +11.572–+11.970 ms); paired CUDA-event
  difference was +0.138 ms (MAD 0.066 ms, range -0.254–+2.214 ms), preserving
  the one slower event observation. Raw results and analysis are in persistent
  `runs/inference-queue/18e2ea71db6347deaa350e49a6ef6672/`; analysis SHA-256 is
  `aa341f2885848fbe7c9b9d0db494845a168d4ee0f1b0d03482ebab3d7dbb9636`.
- Repeated CogVideoX-2B generation three times (49 frames, 50 steps, seed 42).
  All three manifest schemas and referenced artifact hashes validated; each
  output the same 419,799-byte MP4 digest. Generation wall-time
  median/MAD/range was 84.851/0.121/84.665–84.972 s; CUDA-event generation
  interval was 84.850/0.121/84.665–84.971 s. Model-ready time ranged
  29.028–110.642 s and host-to-device event interval 7.073–81.568 s, with
  cache state unknown; no storage/PCIe cause is inferred. Peak allocated GPU
  memory ranged 19,783,726,080–19,784,375,808 B. The repeated runs and MP4s
  remain in persistent `runs/cogvideox-2b-repeated/`. Per-run hashing of the
  13.8 GB model tree dominated post-generation finalization on virtiofs; paired
  instrumentation overhead remains unmeasured. Full ranges and limitations
  are recorded in `VIDEO_GENERATION.md`.
- The Qwen2.5-7B ext4 staging proof is preserved in
  `repro-inputs/model-staging/`. Its two 34-entry checksum inventories compare
  byte-for-byte; each inventory file has SHA-256
  `a5a2627c6906cb80820a00f92ca24cbeea3730279b9b97151654e52631f4c8b3`.
- Final persistent-filesystem manifest audit covered 245/245 run manifests and
  620 referenced artifacts: all schemas, semantic checks and SHA-256 values
  validated. The seven failed runs remain present and validly labeled; none
  were removed from the ledger.
- After the audit, the persistent repository checkout was synchronized to
  `cc889b5`. A source archive and complete Git bundle were generated and
  verified on the attached filesystem. At that snapshot, tar SHA-256 was
  `7e56c1db4a7bf360d61ec1c6aa56581fabb06165076de55ac24a2538153ace02` and
  bundle SHA-256 was
  `4d367b4a9d917aba715edce7ef2c8d50fe5f07001a3842e308ba4d01d4976b44`.
- The first combined-cohort attempt used a virtiofs payload. Its 25 manifests
  are preserved; CPU helper delivery verified, but storage-only and combined
  records failed the independent root-ext4 sector check. No storage effect was
  inferred. The exact 256 MiB payload was then copied to guest ext4, with the
  source and destination SHA-256 both
  `340ef1801b8b674a4f84f65e5536f02c743894899a9d7a9e5af08ed6c428865d`, and a
  same-filesystem guard was added to the runner.
- The corrected combined cohort `db99a790a2414d568d7bbf73c953b1bb` completed
  all 25 balanced trials. Storage delivery was confirmed in 10/10 storage and
  combined trials, and CPU helper time was confirmed in 10/10 CPU and combined
  trials. Paired model-load effects (median/MAD/range) were storage
  -0.0579/0.0236/-0.1743 to -0.0343 s, CPU +0.4801/0.0748/+0.2586 to
  +0.5625 s, combined +0.5123/0.0645/+0.0780 to +0.6115 s, and recovery
  -0.0866/0.0376/-0.1242 to +0.0653 s. CPU PSI moved downward under the
  verified helper, and development-calibrated rules returned symptom on 5/5
  CPU-only faults and four symptoms plus one no-finding on combined faults.
  This is an observed localization miss for system-wide PSI, not held-out
  accuracy. The combined interaction median was +0.1893 s (MAD 0.0673, range
  -0.4503 to +0.2925), too variable for a synergy claim. Checksummed analysis
  SHA-256 is `10bbdd6cd568467e69873dceb7b858c286a6398e8ecffa9b9cf46ec68a4bfb25`.
- Current source regression status after adding the combined runner/analyzer:
  local `194 passed, 2 skipped`; A100 `196 passed`. Held-out diagnostic metrics,
  better CPU telemetry, actual memory-pressure delivery and instrumentation
  overhead remain unmeasured.
- Final combined-cohort ledger audit validated 345/345 manifests and 940
  referenced artifact hashes with no errors. Status counts were 328 completed
  and 17 failed; all 17 failures, including the 10 preserved virtiofs
  setup-mismatch trials, remain in the persistent run tree.
- The persistent checkout and archival snapshots were refreshed after these
  results at `fad118c`. The source tar SHA-256 is
  `1366413fc207459f255d4c46c92f37fd74a4ee9ee5e3167d4dc2b433d9022a60`; the
  complete, verified Git bundle SHA-256 is
  `24f1c8edbb30d3607354957d7e95ba2eb3ea54e29fe7cd9ed6ca6dc351755566`.
- The manuscript abstract, methodology, limitations, and outline now include
  the narrow held-out queue comparison and state that the independent threshold
  matches the evidence engine. No LaTeX compiler (`latexmk`, `pdflatex`, or
  `tectonic`) is installed locally, so PDF compilation remains outstanding.
- A separate five-block Qwen2.5-0.5B queue holdout completed 15 trials and 30
  requests with a new prompt fingerprint and block seed. Its manifest records
  prompt SHA-256 and character count; the prompt text is not stored. The held-
  out evaluator is now implemented with development-only baseline calibration,
  request-level timing and threshold comparators, evidence-engine queue
  localization, and block-bootstrap uncertainty. Synthetic evaluator tests
  pass locally (`198 passed, 2 skipped`). Actual held-out diagnostic metrics,
  The A100 regression suite then passed 200 tests with pytest plugin autoload
  disabled to avoid an incompatible host-installed `libtmux` plugin. The
  held-out results were timing-only 5 TP/1 FP/24 TN/0 FN (precision 0.833,
  recall 1.0, F1 0.909, FPR 0.040); independent threshold and evidence engine
  each had 5 TP/0 FP/25 TN/0 FN (all four metrics 1.0, top-1 queue localization
  1.0, evidence-engine positive abstention 0). Positive queue-wait proxy
  median/MAD/range was 18.904/0.125/18.721–20.493 ms. With five blocks, the
  bootstrap interval for perfect methods is degenerate and not strong
  uncertainty evidence. The evidence engine did not outperform the simple
  threshold on this task. The completed evaluation JSON is registered in the
  held-out manifest; SHA-256 is
  `feeb9151d83b27c8e72f9b81fa0a315068fa43a9d293f7a587dc97cdde6408fc`.
  Scope remains one model, one GPU guest, one FIFO worker and five positives.
- Extended the held-out queue evaluation to Qwen2.5-7B using the pinned 7B
  development cohort and a distinct prompt fingerprint/seed. The five-block
  holdout completed all 15 trials and 30 requests, with one verified burst
  overlap per block. Paired burst-minus-baseline queue wait was +12.112 ms
  median (MAD 0.275 ms, range +11.810–+14.523 ms); paired CUDA-event
  difference was +0.113 ms (MAD 0.233 ms, range -0.232–+2.604 ms). Recovery
  paired queue wait was -0.006 ms (MAD 0.010 ms, range -0.016–+0.011 ms).
  Timing-only, independent threshold and evidence engine each scored 5 TP,
  0 FP, 25 TN, 0 FN; intervals were degenerate across five blocks. This
  replicates the controlled queue pattern at another model size but does not
  show incremental engine value or broader serving generalization. Raw,
  evaluation and paired-analysis SHA-256 values are recorded in
  `INFERENCE_QUEUE.md`; the manifest validates all 18 artifacts.
- Added Linux per-thread scheduler-wait snapshots around model load, with
  explicit semantics for the summed runqueue-wait signal, and added it as an
  alternative CPU corroborator. The Qwen2.5-0.5B development cohort
  `ebf2830c43264b29b9200e41b82ef031` completed 15/15 trials; model-load paired
  fault-minus-baseline median/MAD/range was +0.372/0.048/+0.231–+0.535 s.
  Development-only engine output was a CPU root-cause candidate on 4/5 faults
  and a symptom on one; system CPU PSI again did not rise.
- Separate held-out 0.5B cohort `9ba4fff1d7c14583aa728b33cc3e07c3` completed
  all 15 randomized trials with a distinct prompt fingerprint and seed. Paired
  fault-minus-baseline model-load time was +0.371/0.080/+0.176–+0.450 s;
  normalized process scheduler-wait difference was +1.361/0.285/+0.696–+1.646.
  On five verified CPU faults and ten baseline/recovery controls, timing-only
  scored 5 TP/2 FP/8 TN/0 FN; independent dual p95 thresholds scored
  5/1/9/0; the evidence engine scored 5/0/10/0. Engine precision, recall, F1,
  and top-1 localization were 1.0; FPR and positive abstention were 0. The
  five-block bootstrap is degenerate for the perfect engine result and does
  not establish general accuracy. Evaluation SHA-256 is
  `d2ca801a3673a6b82b2f7081ea5b26c8650d1d29359aa5d8cf26bb12ded26cb4`.
- The Qwen2.5-7B CPU cohort attempt is preserved as a failure: its first
  recovery startup exceeded the 30-second target cap under two-CPU affinity
  before phase data was written. It is excluded from effects and accuracy.
  The latest full regression suites passed locally (`203 passed, 2 skipped`)
  and on A100 (`205 passed`). The final persistent-filesystem audit validated
  409/409 manifests and all 1,129 referenced artifact hashes with zero errors;
  status counts were 390 completed and 19 failed, including all preserved
  timeout/setup failures. No run remains labeled running. GPU is idle after
  cleanup; the instance remains available for subsequent authorized work.

- Memory-pressure follow-up: three attempts with a temporary user-systemd
  scope (`memory.high=6 GiB`, `memory.max=10 GiB`, swap disabled) remain
  preserved as failures. Allocation and cgroup pressure were observed during
  helper execution, but they did not yield usable synchronized model-load
  evidence. A 7 GiB attempt `946022be01ee4a03a74e008cb3e8abef` completed its
  baseline and marked its first fault failed: helper RSS reached about 5.6
  GiB but missed the requested 6 GiB criterion. Its model-load phase still
  recorded 2,155 high events and 0.151 seconds of PSI, but it is excluded from
  complete treatment results. One detached-service launch was interrupted
  before finalization; its child manifest was changed from `running` to
  schema-validated `failed`, with no raw phase artifact. All failures remain
  preserved.
- The revised protocol uses a 5 GiB helper and 7 GiB/10 GiB/zero-swap
  temporary cgroup. The target waits at the model-load boundary until helper
  RSS verifies allocation; phase telemetry is sampled after release. Runner
  continues all balanced trials after failure. The development cohort
  `ec83fbb411c640238fa4c6ff3688bb9e` completed all 15 trials. Fault RSS
  median/MAD/range was 5,384,507,392/4,096/5,384,499,200–5,384,609,792 bytes.
  All five fault phases had 2,050–2,434 cgroup `memory.high` events and PSI
  fractions 0.0494–0.0665; all ten controls had zero. Model-load median/MAD/
  range was 4.4269/0.0137/4.4132–4.5303 s baseline, 4.7197/0.0760/
  4.6027–4.8217 s fault, and 4.4372/0.0100/4.4152–4.4812 s recovery. Paired
  fault-minus-baseline was +0.2715 s (MAD 0.0897, range +0.0724–+0.3999).
  Analysis SHA-256 is
  `726b9ae49f52eeecd22c4842eef5f64efd8dacb8cf18f6163c3e97b81adaaf03`.
- Separate held-out cohort `d68f30c4ca4d4ab09dd0224f15ee83f9` completed all
  15 trials at commit `053a8dd`; all five helper allocations and all five
  phase-local kernel high-event treatments were verified. Fault model-load
  median/MAD/range was 4.5897/0.0631/4.5266–4.6854 s; paired
  fault-minus-baseline was +0.1997 s (MAD 0.0485, range +0.0442–+0.2536).
  Fault phase PSI fraction was 0.0417–0.0557 and high events 2,244–2,444;
  all ten controls had zero PSI and zero high events. Frozen calibration used
  only ten development baseline/recovery trials: model-load robust band
  median 4.4322 s, MAD 0.01483 s, multiplier 3.5; maximum-healthy PSI
  threshold 0.0. Phase-timing-only, independent PSI threshold and the engine
  each scored 5 TP/0 FP/10 TN/0 FN (precision/recall/F1 1.0; FPR 0); engine
  top-1 localization 1.0 and positive abstention 0. Five-block bootstrap
  intervals are degenerate at these perfect scores and do not establish broad
  accuracy. The engine did not outperform either baseline on this cohort.
  Online detection latency and instrumentation overhead were not measured.
  Evaluation SHA-256 is
  `60164d3477829256d24ebc6cb9235111acc71d48e295a667be8a5f67bc62eb74`;
  held-out distribution analysis SHA-256 is
  `13ef75443a40056e08650f582514b0e3ea9aafbbafda34926421c246bab1ddf1`.
- Full suite passed locally after evaluator addition (`206 passed, 2 skipped`)
  and on A100 (`208 passed`).
- Compile-cache preflight confirms PyTorch 2.7.0, CUDA 12.8, Triton 3.3.0,
  `torch.compile`, and an available A100. No `cuda-checkpoint` or
  `nvidia-snapshot` executable was found; application GPU-state restore was
  not exercised because no compatible checkpoint interface was identified. A
  reproducible cold/warm compile-cache cohort is implemented. Its first launch
  `e1e1bb563d894bdd99222878830195a4` stopped before model execution because
  the launcher omitted a required child authorization argument; stderr is
  preserved and no GPU measurement was produced. The runner now forwards the
  argument and creates a failed manifest when a child exits without raw data.
  The A100 suite passed at `b42215a` (`210 passed`); local tests for the
  failure-preservation fix pass (`3 passed`); full suites and a fresh cohort
  remain pending.
- The retry `8b0222587a984fb48874a60746cf1b49` preserved all nine failed
  child manifests but did not reach model load. `Path.resolve()` followed the
  venv Python symlink to `/usr/bin/python3.12`, which lacks Transformers. The
  cohort runner now preserves the virtualenv path; the focused test verifies
  symlink handling. No compile timing was collected in either failed launch.
- A one-block compile feasibility cohort `4282086c581343468ac649939cdf07b1`
  completed baseline, cold and warm conditions. Cold and warm first-call
  times were 24.804 s and 11.497 s; the warm process reused all 195 existing
  cache files (5.04 MB), with no new cache files. Steady CUDA-event forwards
  were 7.83–8.18 ms; the uncompiled baseline was 17.74 ms. This single block
  confirms cache reuse and is not a distribution estimate. The three-block
  cohort `a6132212aa4142b497e3e74736bce8f4` completed all nine trials and all
  manifests/checksums validated. Cold first-call median/MAD/range was
  24.381/0.174/24.083–24.555 s; warm was 11.303/0.021/11.282–11.354 s.
  Paired cold-minus-warm was 13.027 s (MAD 0.225, range 12.801–13.252); the
  cold/warm ratio was 2.147 (MAD 0.013, range 2.135–2.172). Each warm process
  reused all 195 cached files by hash and created none. Steady CUDA-event
  forward medians were 17.880 ms uncompiled, 7.859 ms cold and 8.180 ms warm.
  This is a three-block one-model result, not a serving-throughput claim.
  Analysis SHA-256 is
  `3e38031c81a1a0084107fa94c00aaa154b1ba010226a46667e35c273b2608941`.
- Full suite after adding the analyzer passed locally (`210 passed, 2 skipped`)
  and on A100 (`212 passed`).
- The compile-cache runner now accepts an explicit pinned model identifier and
  revision. Qwen2.5-7B revision `d149729398750b98c0af14eb82c78cfe92750796`
  completed a balanced three-block cohort (`5a5663de71be4aafb8632b7941a5c353`,
  seed 73025): all nine trials completed. Cold first-call median/MAD/range was
  26.908/0.116/26.792–27.051 s; warm was 12.357/0.001/12.333–12.359 s.
  Paired cold-minus-warm was 14.575 s (MAD 0.119, range 14.433–14.694); the
  ratio was 2.182 (MAD 0.007, range 2.168–2.189). Baseline/cold/warm
  CUDA-event steady-forward medians were 21.808/14.580/16.119 ms. The warm
  processes reused 194 cache files (~5.89 MB). Analysis SHA-256 is
  `dbfdd3004559f0cd72a16c33eff2c6302a0c6b9e170b9afb5d985f99c37416df`.
  Cache archive and manifest are on persistent storage; archive SHA-256 is
  `64483e18a358b44cdef9deaf344b30eae9b8013ad78446b7eee1dbea0341ffa5`.
  GPU utilization and memory were 0% and 0 MiB after completion. Together with
  the 0.5B cohort, compile-enabled cold first calls were about 2.15–2.18 times
  warm first calls, and compiled steady forwards were faster than baseline in
  these small samples. This is a one-guest, three-block-per-model observation,
  not serving throughput or broad generalization.
- Full A100 suite after the model-generalized runner passed 212 tests at
  commit `5493894`; local suite passed 210 tests, 2 skipped. The 7B analysis
  used that source commit and validated all nine raw trials.
- Added an instrumented/control ablation and paired cohort runner; local suite
  passed `213 passed, 2 skipped`, and A100 suite passed 215 tests at
  `f6bbbd4`. Five randomized Qwen2.5-0.5B pairs completed in cohort
  `39bf710405b149d8a439f2938f9f3992`; all ten child manifests validated and
  all log checksums matched. Readiness median/MAD/range was 14.301/1.061/
  13.214–16.480 s instrumented versus 13.323/0.056/13.150–13.379 s control.
  Paired readiness difference was +1.150 s (MAD 1.256, range -0.165–+3.246),
  or +8.75% median paired overhead (MAD 9.54%, range -1.23–+24.53%). Paired
  first-token difference was +0.274 ms (MAD 0.177, range -3.356–+0.451), or
  +1.41% median (MAD 0.89%, range -14.21–+2.30%). Cache states remained
  unknown and the observed spread is substantial; this five-pair estimate
  does not establish stable overhead. It covers this startup measurement
  bundle, not full engine or online detection cost. Raw artifact summary hash
  is `cb302792648b3023611ae590ad06a2fd2e2c9972ee8cd13e797e53ed17906d61`.

- A per-file verified local-ext4 model-cache cohort completed five randomized
  Qwen2.5-0.5B cold/warm pairs. On all cold trials, model-weight pre-load
  residency was 0%, post-load residency 100%, and process `read_bytes` during
  model load was 988,098,560 B. On all warm trials, residency was 100% before
  and after model load and `read_bytes` was zero. Model-load median/MAD/range
  was 4.268/0.032/4.236–4.405 s cold and 3.714/0.033/3.572–3.748 s warm.
  Paired cold-minus-warm was +0.553 s (MAD 0.056, range +0.497–+0.833); all
  five pairs showed a slower cold load. Readiness paired differences ranged
  -0.527 to +3.890 s and first-token differences -0.889 to +0.435 ms, so the
  cache effect is localized to model load. All ten child manifests validated;
  summary SHA-256 is
  `1fef3dddd9e2be18c956232076a3e98b1172dffe39e784c2f5f18630a95cd0d3`.
  The initial direct-script import failure occurred before workload or cache
  change and is preserved with stderr and checksum under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache/failed-launch-import/`
  on persistent storage. The import
  fix and regression test are committed. Local tests passed 216 with 2
  skipped; A100 suite passed 218 tests at `9eccef0`.
- The same verified cache protocol completed on Qwen2.5-7B, with five cold
  and five warm trials and 15,231,271,888 weight bytes. Cold pre-load
  residency was 0%, post-load 100%, and model-load `read_bytes` was
  15,231,279,104 B on all five trials; warm pre/post residency was 100% and
  `read_bytes` zero. Model-load median/MAD/range was 9.377/0.054/
  9.267–9.633 s cold and 5.002/0.037/4.966–5.237 s warm. Paired
  cold-minus-warm was +4.333 s (MAD 0.193, range +4.126–+4.631); each pair
  was slower cold. Readiness paired differences ranged +4.133–+10.168 s;
  first-token differences ranged -0.735–+0.732 ms. Thus the cache effect is
  localized to model load in both model sizes. All ten child manifests and
  trial-log hashes validated; cohort `b956acf902954f8ea69d81a7136ac730`
  summary SHA-256 is
  `af792019a787d056e853c7e6a44042fc1db1829140141b4b2873e9ea5c0d806f`.
  GPU was idle at 0% utilization and 0 MiB after completion.

## Selected validated inference results

- Added a baseline-calibrated model-weight cache candidate rule and an offline
  evaluator comparing phase-timing-only, independent normalized `read_bytes`,
  and the cross-layer engine. The development cohort uses five verified warm
  0.5B trials. A separate five-cold/five-warm holdout completed; every method
  scored 5 TP/0 FP/5 TN/0 FN, precision/recall/F1 1.0 and FPR 0. The engine
  had top-1 localization 1.0 and positive abstention 0; overall abstention was
  0.5. Bootstrap intervals are degenerate; no incremental engine advantage
  is shown. The evaluation SHA-256 is
  `bcf7d13c15b463b7b4dba515baed864dfffb6b084164c490e001f60240a2a4bf`.
  The held-out cache effect is limited to local-ext4 model-load time; online
  detection latency and full engine overhead remain unmeasured. The A100 suite
  passed 221 tests at `aaa07d4`; local suite passed 219, 2 skipped.
- Ten of ten no-fault fixed-affinity Qwen2.5-0.5B baseline trials completed on
  the current A100 as cohort `2e13d1874aa444beb9b24b81e6b932c7`. Model-load
  median/MAD/range was 4.154/0.035/4.072–4.251 s; system CPU PSI fraction
  0.1251/0.0007/0.1210–0.1280; process runnable-wait fraction
  2.150/0.138/1.632–2.306. All child manifests and log hashes validated.
  Summary SHA-256 is
  `a8779bb2d1e0680c6047c86c8ee06d69c47a78dd598cba3a2224d86c5304cb8d`.
- Ran the authorized held-out five-block combined CPU/storage cohort on the
  same A100 as `bad15442376f41f88d9c32186844b375`. All 25 target starts
  completed; all 10 CPU helper and 10 direct-read deliveries were independently
  verified. Each storage trial read 536,870,912 B and advanced the ext4 device
  counter by 2,978,456 sectors. The 10 CPU helper trials used 17.34 s CPU time
  median (MAD 0.10, range 16.87–20.66 s). Parent/child manifests, logs, and
  summary checksum validated. Persistent summary SHA-256:
  `1566846fde35952920f01b4b5af1b46d6465ccc9d89ffde4cf000ab0894e25c6`.
- Held-out model-load median/MAD/range was 4.338/0.031/4.307–4.404 s for
  baseline, 4.362/0.039/4.323–4.428 s for storage, 4.977/0.007/4.970–5.098 s
  for CPU, 4.985/0.082/4.765–5.069 s combined, and 4.406/0.051/4.355–4.514 s
  for recovery. Paired CPU-minus-baseline was +0.662 s (MAD 0.023, range
  +0.582–+0.695); combined-minus-baseline was +0.668 s (MAD 0.093, range
  +0.362–+0.761); storage-minus-baseline was +0.015 s (MAD 0.009, range
  -0.050–+0.121). Thus CPU contention affected model load in every block,
  while this verified storage treatment did not show a consistent delay.
- The frozen diagnostic comparison revealed baseline drift. Relative to the
  separate 10-trial development baseline, phase timing scored 10 TP, 12 FP,
  3 TN, 0 FN (precision 0.455, recall 1.0, F1 0.625, FPR 0.80); the
  independent scheduler threshold scored 10 TP, 15 FP, 0 TN, 0 FN (precision
  0.40, recall 1.0, F1 0.571, FPR 1.0). The engine matched phase timing at
  10 TP, 12 FP, 3 TN, 0 FN, with 1.0 top-1 on the ten CPU-helper-delivery
  positives and 0.12 root-candidate abstention. It classified all five
  recovery trials and four storage trials as CPU root-cause candidates.
  Process runnable-wait in held-out baseline was 3.493 median versus 2.150 in
  development; the absolute scheduler threshold therefore fired on every
  held-out negative. This is a held-out false-positive result and shows no
  incremental diagnostic value over timing-only. The positive label denotes
  verified helper delivery, not proof that CPU contention caused every
  individual slowdown. Block-bootstrap 95% intervals for engine F1 were
  0.571–0.714 and for FPR 0.533–1.0. Evaluation SHA-256:
  `41083be070d2eaf737e928159a2a9394bfc37c22d6e46b54bbdb19391fa741dc`.
- A separately reproducible paired-block analysis reports the within-block
  effects above and preserves all five individual differences. Process
  runnable-wait CPU-minus-baseline was +2.501 median (MAD 0.052, range
  +2.257–+2.552), while system CPU PSI changed by -0.0272 (MAD 0.0029,
  range -0.0301–-0.0220). PSI moves opposite to the injected CPU treatment
  here; it cannot corroborate the cause. Paired-analysis SHA-256:
  `a7981abca4274eb44bce4e8b02abcaabd884c45ad7ec9c1250e96ec1c76d7ec1`.
  Persistent raw data and both analyses remain on the attached filesystem.
- A second-model Qwen2.5-7B calibration cohort (`02024cb630a84d4985eb972e766cea7b`)
  completed 10/10 no-fault startup trials at revision
  `d149729398750b98c0af14eb82c78cfe92750796`. Model-load median/MAD/range was
  11.967/0.069/11.643–12.038 s; CPU PSI was 0.6002/0.00095/0.5992–0.6120;
  process runnable-wait fraction was 14.198/0.065/14.107–14.373. All raw
  records and trial logs validated. Summary SHA-256:
  `0dd1892afbd9333619645d0b84dc23252bcbe2f7bc47b6643248656b077e3ae8`.
- Ran five randomized blocks of baseline, storage-only, CPU-only, combined,
  and recovery Qwen2.5-7B startup trials as cohort
  `3acd7414cdb24b309640fabd2eb0dcb4`. All 25 target runs completed, and all
  ten CPU and ten storage helper deliveries verified. Storage helpers each
  read 536,870,912 B with matching helper `read_bytes`; ext4 device-sector
  delta was 30,797,168 sectors, including the simultaneous 15.23 GB model
  read. CPU helper CPU time was 31.86/0.325/29.86–33.08 s. Parent/child
  manifests and logs validated. Cohort summary SHA-256:
  `213487744bce12e61c51886f07778f1a4843d08b704ec5cf7009d8682593b279`.
- Paired model-load median/MAD/range (seconds) was baseline
  15.350/0.165/15.019–15.516; storage 15.532/0.074/15.156–15.624; CPU
  22.790/0.071/22.240–23.526; combined 23.029/0.538/22.486–23.620; recovery
  15.549/0.068/14.969–15.617. CPU-minus-baseline was +7.333 s (MAD 0.112,
  range +7.221–+8.176); combined-minus-baseline +7.561 s (MAD 0.425, range
  +7.136–+8.438); storage-minus-baseline +0.126 s (MAD 0.062, range
  +0.064–+0.439); recovery-minus-baseline +0.034 s (MAD 0.116, range
  -0.311–+0.570). The CPU effect repeated in all five blocks; the direct-read
  treatment had a small positive paired effect, much smaller than CPU
  contention. System CPU PSI fell by 0.232 (MAD 0.0059) for CPU versus
  baseline; runnable-wait rose by 1.030 (MAD 0.148). PSI again moved opposite
  to the injected CPU treatment.
- The separate 10-run baseline did not transport across time: the five
  held-out baseline model-load median was 15.350 s versus 11.967 s in
  calibration; runnable-wait medians were 17.873 versus 14.198. Frozen
  phase-timing-only, scheduler-threshold, and engine CPU-localization methods
  each scored 10 TP, 15 FP, 0 TN, 0 FN (precision 0.40, recall 1.0, F1 0.571,
  FPR 1.0). The engine emitted a CPU root-cause candidate in all 25 conditions,
  including every baseline, storage, and recovery control. Thus top-1 over the
  ten CPU-helper positives is not evidence of useful localization; this is a
  held-out failure. The paired randomized treatment contrast is strong, while
  static cross-time diagnosis is not. Paired analysis SHA-256:
  `a48a593f0a5ad9cc35dd3ed13f2ab19960a4a3c30e385fda150e214486001032`;
  evaluation SHA-256:
  `985aa2819e89cdf564adb960d457c7ea90a160ec6b17d2851451429dc576a15d`.
- Recalibrating the same current rule from the five baseline controls within
  the 7B cohort reduced sensitivity: it produced a CPU root candidate in only
  one of five CPU-only trials and two of five combined trials; the others were
  symptoms. This is exploratory same-cohort analysis, not held-out accuracy.
- Added a calibration-health gate that uses at least five independently
  designated healthy probes. It flags calibration drift only when a robust
  outlier is present in both a lifecycle phase and subsystem-signal family;
  unsupported or partial calibration shifts also force abstention. The
  threshold is the baseline's existing robust multiplier, not a workload-
  specific timing constant. Applying it retrospectively to the two preserved
  holdouts detected drift in model-load, CPU PSI, and runnable-wait in both.
  It reduced FPR from 0.80 to 0 and from 1.0 to 0, respectively, by abstaining
  on all 25 trials in each cohort. Recall was 0, positive abstention 1.0, and
  overall abstention 1.0. This is an explicit safety/coverage tradeoff, not a
  successful localization result; the comparison used known controls from
  those cohorts and is not online evaluation. Updated evaluation hashes are
  `41083be070d2eaf737e928159a2a9394bfc37c22d6e46b54bbdb19391fa741dc` (0.5B)
  and `985aa2819e89cdf564adb960d457c7ea90a160ec6b17d2851451429dc576a15d`
  (7B).
- With the gate frozen, collected a new prospective five-block Qwen2.5-0.5B
  cohort `c19d91d67eff44cf96cee5562a8093bb` at commit `8f9b31e`. All 25
  trials completed, with all ten CPU and ten storage helper deliveries
  verified. Summary SHA-256:
  `30878cf42418d201b2e198b61068a1c426866697df747a6cf0118722af25d4bc`.
  Model-load median/MAD/range was 4.375/0.017/4.358–4.543 s baseline,
  4.392/0.011/4.367–4.402 storage, 4.974/0.018/4.711–5.018 CPU,
  5.010/0.012/4.815–5.041 combined, and 4.365/0.023/4.329–4.439 recovery.
  Paired CPU-minus-baseline was +0.596 s (MAD 0.035, range +0.168–+0.643);
  combined-minus-baseline was +0.617 s (MAD 0.033, range +0.441–+0.650);
  storage-minus-baseline was +0.007 s (MAD 0.037, range -0.151–+0.045).
  CPU association repeated in five blocks; this storage treatment had no
  consistent effect. Process runnable-wait CPU-minus-baseline was +2.443
  (MAD 0.235, range +0.674–+2.678), while system CPU PSI decreased by
  0.0219 (MAD 0.0025).
- The frozen external calibration still drifted on this prospective cohort:
  timing-only and the ungated engine each scored 10 TP, 14 FP, 1 TN, 0 FN
  (F1 0.588, FPR 0.933); scheduler-only scored 10 TP, 15 FP, 0 TN, 0 FN.
  The drift gate abstained on all 25, yielding FPR 0 and recall 0. This
  prospective result confirms the static-baseline failure and safe but
  zero-coverage gate behavior. Expanded evaluation SHA-256:
  `3a11d51f6d0ca438a556c59ec255fbf94822f47841150e4d73c136f5f890e566`.
- Control-only recalibration uses the five randomized baseline trials as
  healthy calibration and scores the 20 storage/CPU/combined/recovery trials;
  fault labels do not enter calibration. On the fresh 0.5B cohort, both
  contemporaneous phase-timing-only and the evidence engine scored 10 TP,
  0 FP, 10 TN, 0 FN (F1 1.0, FPR 0, top-1 1.0). The evidence engine adds no
  value over the simpler phase rule in this cohort. Five-block bootstrap
  intervals are degenerate at the observed perfect score. On the earlier 0.5B
  holdout, contemporaneous engine scored 10/0/10/0 and contemporaneous phase
  timing 10/1/9/0; on 7B, the evidence engine scored 3/0/10/7 (recall 0.30,
  F1 0.462, abstention 0.85), while contemporaneous phase timing scored
  10/0/10/0. Thus current subsystem corroboration improves one small 0.5B
  holdout by one false-positive decision but underperforms timing-only on 7B.
  Results use held-out baseline controls for calibration, so they quantify a
  controlled calibration protocol, not free online serving behavior.
  Prospective paired-analysis SHA-256:
  `09dd0f2c3bd15a0c220e4632cb607841664bb94536c2234843917de51779751f`.
- Research direction now centers on calibration drift and supported abstention.
  Preserve both failed static-baseline evaluations. The drift gate has also
  been tested on fresh prospective 0.5B and 7B cohorts and abstained on all 25
  trials in each (zero recall); the next design must improve coverage without
  reintroducing drift-driven false alarms and must include calibration cost.
- Additional held-out fault categories and models; broader top-k localization
  and online detection-latency assessment; full diagnostic-engine overhead.
- Extend memory-pressure severity and model coverage. A 7B replication now
  shows a cross-model false-positive failure and a same-cohort current-control
  comparison where PSI-only exceeds the phase-plus-PSI engine; no incremental
  engine value is claimed. Full diagnostic-engine overhead remains unmeasured.
- Broader session lengths, queue arrival patterns and serving implementations;
  compile-cache sequence-length generalization; stronger per-process CPU
  and GPU/storage telemetry.
- Systematic related-work verification and manuscript review. No merge to
  `main`, instance termination, or paper submission has occurred.
- After the current software and documentation updates, the local regression
  suite passed 232 tests with 2 skipped; the A100-host suite passed 234 tests
  with third-party pytest plugin autoload disabled for the existing host
  environment. The A100 had no active research process, 0% GPU utilization,
  and 0 MiB GPU memory at the final check.

## Latest prospective 7B evaluation

- Repeated the frozen-method prospective five-block CPU/storage cohort on
  Qwen2.5-7B as `518d0c52eaf74834b8c701876500f345`. All 25 targets completed;
  independent helper telemetry verified all ten CPU and ten storage fault
  deliveries. Model-load median/MAD/range (s): baseline 15.524/0.095/
  15.154–15.699; storage 15.376/0.087/15.047–15.632; CPU 23.377/0.051/
  21.228–23.764; combined 23.527/0.040/23.388–23.637; recovery
  15.260/0.175/15.031–15.522. Paired CPU-minus-baseline was +7.939 s
  (MAD 0.126, range +5.704–+8.224); combined-minus-baseline +8.113 s
  (MAD 0.121, range +7.824–+8.234); storage-minus-baseline -0.107 s
  (MAD 0.140, range -0.323–+0.108).
- Frozen external calibration yielded 10 TP/15 FP/0 TN/0 FN for phase timing,
  engine, and scheduler; the drift gate abstained on all 25. Current-control
  evaluation (five baseline trials for calibration, 20 remaining trials
  scored) gave phase timing 10/0/10/0 and engine 9/0/10/1 (F1 0.947, FPR 0,
  top-1 0.9, abstention 0.55). Five-block bootstrap 95% intervals were
  recall [0.7, 1.0] and F1 [0.824, 1.0]. The engine improves over the earlier
  7B result (3/10 recall) but still trails phase timing (10/10); no incremental
  diagnostic value is established.
- Persistent artifacts are under
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/combined-contention-prospective-7b/518d0c52eaf74834b8c701876500f345/`.
  Summary SHA-256 `2569a91eb1624262640fcc9879aaf87f4f52983f2917377f13d61b5ebfa59ee2`,
  paired analysis `754b8ad13130cbb952f11957426b8e0cbedd80273281dbba772fe547623a4cc4`,
  evaluation `93cdfcaac36476fa69dd6fb6e16f3e5c1bac89f3786ed11f376fb5c519cc73a0`.
  All values matched their sidecars. Final GPU check: A100 0% utilization,
  0 MiB memory; no experiment worker remains active. Instance remains running.

## Qwen2.5-7B memory-pressure generalization

- Parameterized `run_memory_allocation_cohort.py` with a `--model` option,
  preserving its prior 0.5B default, and added a control-only memory evaluator
  that fits five healthy controls and scores fault/recovery trials. Commits
  `5fff496` and `b2c822b` contain these runner/evaluator changes and tests.
- Ran cohort `0f56a8248da34c2fb3732dca775d49a3` on pinned Qwen2.5-7B revision
  `d149729398750b98c0af14eb82c78cfe92750796`. Five balanced blocks produced
  15/15 successful targets and 5/5 verified helper allocations. Bounds were a
  5 GiB resident helper, 30-second helper lifetime, 60-second target timeout,
  two fixed target CPUs plus a separate helper CPU, `memory.high=20 GiB`,
  `memory.max=28 GiB`, and zero swap in a temporary user-systemd scope. No OOM
  or timeout occurred; the temporary scope and all processes were removed.
- Model-load median/MAD/range was 17.022/0.380/16.501–17.402 s baseline,
  19.360/0.173/18.261–19.626 fault, and 16.553/0.258/16.295–17.244 recovery.
  Paired fault-minus-baseline was +2.445 s (MAD 0.487, range +0.970–+3.125);
  recovery-minus-baseline was -0.179 s (MAD 0.363, range -0.996–+0.743).
  Fault-phase PSI increase was +0.164 median (MAD 0.010, range +0.154–+0.196).
  Baseline and recovery themselves recorded about 4.9k phase-local high events
  and PSI 0.221–0.248 under the chosen cgroup high watermark; fault trials
  recorded 20.1k–20.4k events and PSI 0.392–0.421.
- Frozen 0.5B calibration marked every 7B trial positive (all methods 5 TP,
  10 FP, 0 TN, 0 FN; F1 0.5, FPR 1.0), confirming cross-model calibration
  failure. With five randomized 7B baselines used for current calibration,
  phase-only and evidence engine each scored 4/0/5/1 (F1 0.889, FPR 0,
  recall 0.8); independent PSI threshold scored 5/0/5/0 (F1 1, FPR 0).
  Timing/engine block-bootstrap intervals were recall [0.4, 1.0], F1
  [0.571, 1.0]. This is a control-based treatment evaluation, not an
  independent holdout, and the conjunction does not beat PSI-only.
- The cross-model and current-control evaluators validated all 15 parent and
  child manifests and artifact hashes. Persistent directory:
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/memory-pressure-7b/0f56a8248da34c2fb3732dca775d49a3/`.
  Summary SHA-256 `cb302137b0e89366dd82a4ba87586f417debcbe96418b005ffa1103e2a15e05c`;
  paired analysis `9b672aeda9fa072db5eb7442cb38af46fd1494629119d5909882d46a6a3e775a`;
  cross-model evaluation `bd286a2ad65a8f4a78e2a80613f0389a22186abf0fa4c6bc8572be035a019e6a`;
  current-control evaluation `9681e365b8abf9f54b3020326a3cb3e7c58c294c726e03b7880733c7b0e9eb88`.
- Full suites after the evaluator change: local 232 passed, 2 skipped; A100
  234 passed with system pytest plugin autoload disabled. Final check: GPU 0%,
  0 MiB; no research process or temporary scope remains. Instance is still
  running and was not terminated.

## Qwen2.5-7B instrumentation-overhead extension

- Ran five randomized instrumented/control pairs with the startup runner on
  pinned Qwen2.5-7B revision `d149729398750b98c0af14eb82c78cfe92750796`.
  All ten trials completed, and all ten child manifests, referenced artifacts,
  and trial-log hashes validated. Cache state remains unknown.
- Readiness was 16.779/0.345/16.434–20.144 s control and
  17.832/0.690/16.885–18.524 s instrumented (median/MAD/range). Paired median
  instrumented-minus-control was +1.053 s (MAD 1.037, range -3.002–+2.090),
  or +6.28% median percent overhead (MAD 6.44 percentage points, range
  -14.90–+12.72). Its block-bootstrap 95% intervals were -3.002–+2.090 s and
  -14.90–+12.72%.
- First-token latency was 23.749/0.272/23.477–24.754 ms control and
  23.913/0.157/23.562–24.226 ms instrumented. Paired median was +0.164 ms
  (MAD 0.566, range -0.780–+0.729), or +0.69% (MAD 2.41 percentage points,
  range -3.15–+3.10). Bootstrap 95% intervals were -0.780–+0.729 ms and
  -3.15–+3.10%. Both intervals span zero; five pairs do not support a stable
  cost estimate. Full diagnostic-engine overhead remains unmeasured.
- Added and tested `analyze_instrumentation_overhead.py` for deterministic
  block-bootstrap intervals; commit `2369b7b` includes the analysis and test.
  Persistent directory:
  `/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/instrumentation-overhead-7b/a63aff2a55114b7e9151e1fc92c658e2/`.
  Cohort SHA-256 `62d2b2d2bd9a14f3b93d382348f0b62653500f0951bbf1309b99c9f425fa531a`;
  paired analysis `1cb51d253675ebaf507e8741b9ec3ac4ae10e41415b0ae0081fcb885f8f9650e`.
- After the analysis-tool change, local regression passed 235 tests with 2
  skipped; the latest A100 suite passed 237 tests with system plugin autoload
  disabled. The two local skips are optional torch-dependent tests; both ran
  and passed on the A100. GPU is idle at 0% and 0 MiB with no remaining
  experiment worker.

## Post-phase decision computation benchmark

- Added `benchmark_diagnostic_decision.py` and regression coverage for direct
  script invocation. The tool validates and replays the 7B memory cohort,
  fitting from its five baseline controls, then times phase-only, PSI-only and
  evidence-engine computation after telemetry objects already exist.
- The first direct A100 launch failed before reading trials because the script
  import path omitted the repository root. No benchmark sample was taken. The
  path was fixed, `--help` direct invocation was regression-tested, and the
  successful run below uses the corrected commit.
- Each method was called 5,000 times for each of ten fault/recovery records.
  Per-call median/p95/p99 was 20.22/25.19/31.64 microseconds for the engine,
  0.59/0.61/0.66 microseconds for phase timing, and 0.20/0.21/0.23
  microseconds for PSI-only. The engine's median across ten trial-level
  medians was 20.165 microseconds, with block-bootstrap 95% interval
  19.871–24.830 microseconds. This measures post-phase computation only;
  telemetry capture and onset-to-alert latency are not measured.
- Persistent result is `decision-latency.json` in the 7B memory cohort;
  SHA-256 `47e47db76947a67e00a72ffb143760fe12ac28ba7d348872d445d3393c616716`.
  Commit `4918725` includes the direct-run import fix and its regression test.
- Latest regression suites: local 235 passed, 2 optional torch tests skipped;
  A100 237 passed, including both optional tests. The A100 shows 0% GPU and
  0 MiB allocated with no experiment processes remaining.
