# Torch compile-cache experiment

This experiment separates model load and host-to-device time from TorchInductor
cache behavior. It uses pinned local-ext4 Qwen2.5-0.5B and Qwen2.5-7B
checkpoints and runs one inference forward with gradients disabled. The
measured steady forward is also bracketed with CUDA events and explicitly
synchronized.

Each balanced block has three fresh-process conditions: compile disabled,
cold compile cache, and warm compile cache. The cold condition starts with a
new block-specific local-ext4 cache directory. The warm condition reuses that
directory in a new process. The baseline position is randomized while cold
always precedes warm. Cache file counts, bytes and a tree digest are recorded
before and after each compiled trial. Trial logs, raw measurements and
checksummed manifests are stored on the persistent filesystem. Each trial has
a 900-second cap and failures remain in the cohort.

The three-block cohort `a6132212aa4142b497e3e74736bce8f4` completed all nine
trials. Cold first-call median/MAD/range was 24.381/0.174/24.083–24.555 s;
warm was 11.303/0.021/11.282–11.354 s. Paired cold-minus-warm median was
13.027 s (MAD 0.225, range 12.801–13.252), a cold/warm ratio of 2.147
(MAD 0.013, range 2.135–2.172). Each warm process reused all 195 existing
cache files by SHA-256 and created none. Baseline, cold and warm steady
CUDA-event forward medians were 17.880 ms, 7.859 ms and 8.180 ms,
respectively. The compiled forward is faster after its first call, but the
first-call host cost remains 11–25 seconds in this setup. This result covers
one model, one A100 guest and three paired blocks; it is not end-to-end serving
throughput. Analysis SHA-256 is
`3e38031c81a1a0084107fa94c00aaa154b1ba010226a46667e35c273b2608941`.

The same protocol completed on Qwen2.5-7B revision
`d149729398750b98c0af14eb82c78cfe92750796`, cohort
`5a5663de71be4aafb8632b7941a5c353` (seed 73025). All nine trials completed.
Cold first-call median/MAD/range was 26.908/0.116/26.792–27.051 s; warm was
12.357/0.001/12.333–12.359 s. Paired cold-minus-warm was 14.575 s
(MAD 0.119, range 14.433–14.694); the paired cold/warm ratio was 2.182
(MAD 0.007, range 2.168–2.189). Warm processes reused the 194 cache files
present in the cache tree; their aggregate size was about 5.89 MB. Steady
CUDA-event forward medians were 21.808 ms uncompiled, 14.580 ms cold-compiled,
and 16.119 ms warm-compiled. The warm steady-forward time is slightly higher
than the cold compiled value in this three-block sample, so no cold/warm
steady-execution difference is claimed. Analysis SHA-256 is
`dbfdd3004559f0cd72a16c33eff2c6302a0c6b9e170b9afb5d985f99c37416df`.
The cache archive on persistent storage is 18,974,720 bytes with SHA-256
`64483e18a358b44cdef9deaf344b30eae9b8013ad78446b7eee1dbea0341ffa5`.

Across these two small cohorts, compile-enabled first calls were about 2.15–
2.18 times slower with a cold cache than with the verified warm cache. The
compiled steady forward was faster than baseline for both models. These
observations cover one guest and three blocks per condition per model; they do
not establish serving throughput, cache behavior across revisions, or broader
model generalization. CUDA-event intervals describe stream execution for the
steady forward and do not include first-call host compilation or cache work.

`compile_or_cache_first_call` includes graph capture, compilation or cache
loading and the first execution. `steady_forward_host` includes a second
forward and completion wait. `cuda_event_execution_s` records device stream
execution for that second forward; it does not include host compilation work.
The experiment measures a compiled model forward, not autoregressive serving
throughput or end-to-end time to first token.

The environment preflight found PyTorch 2.7.0, CUDA 12.8, Triton 3.3.0,
`torch.compile`, and a usable A100 device. No `cuda-checkpoint` or
`nvidia-snapshot` executable was found. A CUPTI checkpoint header is present,
but it does not by itself establish application GPU-state checkpoint/restore
support; no restore experiment is claimed.

The first cohort launch `e1e1bb563d894bdd99222878830195a4` stopped before any
model workload because the child CLI did not receive its required
authorization argument. Its stderr is retained on the persistent filesystem;
it contains no performance result. The launcher now passes that argument and
creates a failed raw record and manifest if a child exits before telemetry.
The follow-up cohort `8b0222587a984fb48874a60746cf1b49` preserved nine
failed child manifests but also stopped before model load: resolving the
virtualenv's Python symlink changed it to `/usr/bin/python3.12`, which lacks
Transformers. The runner now preserves the virtualenv executable path rather
than resolving the symlink. Neither failed cohort contains compile timing.

## Reproduction

```bash
systemd-run --user --scope --collect \
  --setenv=PYTHONPATH=/lambda/nfs/datapath-doctor-research/inference-2026-12-29/repo/src \
  /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  /lambda/nfs/datapath-doctor-research/inference-2026-12-29/repo/experiments/research/run_compile_cache_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-python /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  --cache-root /home/ubuntu/inference-research/compile-cache \
  --repetitions 3 --seed 73021 \
  --budget-authorization "user-authorized A100 inference research" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/compile-cache
```

For the 7B replication, use `--model-dir
/home/ubuntu/inference-research/models/Qwen2.5-7B`, add
`--model Qwen/Qwen2.5-7B --model-revision
d149729398750b98c0af14eb82c78cfe92750796`, and set seed 73025 and output root
to `.../runs/compile-cache-7b`.
