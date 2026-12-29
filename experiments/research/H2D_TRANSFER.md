# Pageable, pinned, and host-delay transfer pilot

This cohort compares 64 MiB host-to-device copies from pageable and pinned
host buffers and adds a 25 ms software pause before a pinned copy. Five
balanced blocks randomize `pageable`, `pinned`, `pinned_delay`, and
`pinned_recovery`. Every measured copy uses one CUDA stream and an explicit
completion synchronization.

The runner separately records host copy-submission time, post-submission
completion wait, CUDA-event interval, copied byte count, byte checks, peak
allocated device memory, and the actual host pause. The injected pause occurs
before CUDA event recording and copy submission. It tests whether host delay
and device execution stay distinguishable; it does not inject a PCIe, device,
or driver fault.

Resource bounds are 128 MiB per host buffer, one transfer stream, a 25 ms
maximum injected pause, and a 30-second per-trial timeout. The runner makes no
host-wide or GPU-wide configuration changes. A failure preserves completed
trial records, marks the cohort failed, and stops further trials.

Reproduce on the approved A100 instance from a clean committed checkout:

```bash
python experiments/research/run_h2d_transfer_cohort.py \
  --size-bytes 67108864 --repetitions 5 --seed 8237 \
  --budget-authorization "user-authorized bounded GPU experiment" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/h2d-transfer
```

Report the two buffer types separately. The delayed pinned condition is a
host-side injection, not evidence of a slow device transfer.
