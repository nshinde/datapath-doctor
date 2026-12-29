# Application-level read-delay pilot

This experiment injects a controlled software sleep before each chunk read in
the explicit Qwen2.5-0.5B weight-read runner. It is a reproducible application
delay scenario. It is not a network measurement and does not characterize
remote-storage latency.

## Bounds and design

- Fixed input: pinned 988,097,824-byte `model.safetensors` on guest ext4,
  verified by SHA-256 before the cohort.
- Read shape: 8 MiB chunks in every condition, preserving identical syscall
  granularity.
- Fault: 25 ms sleep before each actual chunk read, at most 25 seconds total
  requested sleep per process. The current checkpoint yields about 2.95 s of
  requested sleep.
- Other stages: Safetensors deserialization and synchronized CUDA transfer are
  retained and measured; no model forward pass or concurrent sessions run.
- Repetition: five balanced blocks of baseline, fault and recovery in
  seed-randomized order. Every trial has a 30-second process timeout.
- Evidence: the runner records actual read chunk count, requested and realized
  sleep duration, storage-read phase timing, checksum, deserialization,
  transfer completion, raw output, and a validated manifest.
- Cleanup: each runner is a separate process and is stopped by the runner at
  the cap. No global cache, network, storage, or host settings are changed.

The model is local ext4. Cache state is not forced; labels remain unknown for
this cohort. The intended delay is independently recorded around each sleep,
separately from total storage-read wall time. This confirms delivery of the
software perturbation but does not establish a remote bottleneck.

## Reproduction

```bash
python experiments/research/run_read_delay_cohort.py \
  --weights /home/ubuntu/inference-research/models/Qwen2.5-0.5B/model.safetensors \
  --repetitions 5 --seed 9517 \
  --budget-authorization "user-authorized bounded fault pilot" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/read-delay
```

The cohort summary records order, per-run status, per-condition distributions,
and each trial path. Validate and calculate paired differences with:

```bash
python -m datapath_doctor.read_delay_analysis \
  /path/to/cohort-directory \
  --output /path/to/cohort-directory/validated-analysis.json
```

Preserve any failure or timeout and do not relabel this scenario as a physical
network fault.

## First completed pilot

The complete cohort is
`c2d3f992dea240e9b37fb98753ab1dc7`, with five successful trials per
condition. Storage-read median / MAD / min–max were 1.800 / 0.068 / 1.731–
1.892 s baseline, 4.776 / 0.013 / 4.764–4.928 s fault, and 1.842 / 0.049 /
1.794–1.921 s recovery. Fault runs independently recorded 118 sleeps and
2.9592 s median realized delay (MAD 0.00002 s, range 2.95917–2.95954 s),
against 2.9500 s requested. Paired fault-minus-baseline storage-read
differences had median 2.995 s, MAD 0.073 s, and range 2.889–3.128 s. The
recovery-minus-baseline paired range includes zero. Cache state remains
unknown. The observed phase shift is consistent with the injected software
delay; this is not a remote-storage or network bottleneck result.
