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

## First A100 cohort

The completed cohort is
`73ed0eb1cb7d42b38c8cad0a55b47e37`. All 20 copies passed the endpoint-byte
check. For pageable buffers, host-submit and CUDA-event interval medians were
5.238 ms (MAD 0.035 ms, range 5.130–5.284 ms) and 5.225 ms (MAD 0.043 ms,
5.138–5.280 ms). For pinned buffers they were 0.064 ms (MAD 0.008 ms,
0.051–0.107 ms) and 2.836 ms (MAD 0.009 ms, 2.758–2.850 ms). The injected
host-delay condition recorded 25.083 ms realized delay (MAD 0.002 ms,
25.075–25.097 ms), with a 2.973 ms CUDA-event interval (MAD 0.027 ms,
2.809–3.000 ms). Recovery pinned interval median was 2.848 ms (MAD 0.016 ms,
2.764–2.864 ms). Peak allocated GPU memory was 64 MiB in every trial.

The event interval does not measure PCIe bandwidth independently. The
host-side delay occurred before the event interval and remained separate in
the record; the data do not show that a real transfer was delayed.
