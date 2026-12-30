# Torch compile-cache experiment

This experiment separates model load and host-to-device time from TorchInductor
cache behavior. It uses the pinned local-ext4 Qwen2.5-0.5B checkpoint and runs
one inference forward with gradients disabled. The measured steady forward is
also bracketed with CUDA events and explicitly synchronized.

Each balanced block has three fresh-process conditions: compile disabled,
cold compile cache, and warm compile cache. The cold condition starts with a
new block-specific local-ext4 cache directory. The warm condition reuses that
directory in a new process. The baseline position is randomized while cold
always precedes warm. Cache file counts, bytes and a tree digest are recorded
before and after each compiled trial. Trial logs, raw measurements and
checksummed manifests are stored on the persistent filesystem. Each trial has
a 900-second cap and failures remain in the cohort.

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
