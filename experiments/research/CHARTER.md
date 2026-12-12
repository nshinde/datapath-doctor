# Datapath Doctor Research Charter

## Purpose

Extend the public Datapath Doctor project into a reproducible, evidence-driven diagnostic framework for training and inference infrastructure. Preserve existing training diagnostics and compatibility. The eventual research paper must be supported by recorded observations, not assumed improvements.

## Scope

Investigate model-weight loading; GPU snapshot and restore; storage and network bottlenecks; CPU scheduling and NUMA placement; GPU transfers; distributed inference; session-level latency; and fleet utilization. Evaluate detection accuracy, false-positive rate, detection latency, instrumentation overhead, and measured operational improvement.

## Independence and safety

- Use only public/open models, public datasets, and infrastructure the project explicitly authorizes.
- Do not use or disclose Reactor proprietary code, models, designs, data, or infrastructure without explicit authorization.
- Keep fault injection disabled by default. Before any injection, record the isolated target, fault, scope, duration, resource ceiling, rollback, and explicit authorization. Never inject in shared or production infrastructure.
- Do not provision paid resources without explicit authorization. Stop before workloads that exceed the authorized resource/time budget.
- Do not report synthetic or simulated output as a hardware measurement. Do not fabricate, interpolate, or infer performance results.

## Evidence and reproducibility

Every experiment must retain raw outputs and a manifest that records the source commit, command, environment, workload, model/data provenance, hardware, software and driver versions, configuration, fault parameters (or `none`), timestamps, and resource use. Preserve failed and incomplete runs with their status. Derived statistics must identify the raw run IDs and analysis procedure. Any anonymization or omission must be documented.

Use repeated runs and report sample count, central tendency, dispersion or confidence interval, and measurement limitations. Establish the baseline before comparing a change. Compare diagnostics against labeled conditions where feasible, report the confusion matrix and detection latency, and separately measure instrumentation overhead. Claims of practical improvement require paired or otherwise controlled measurements and uncertainty, not only a best run.

## Compatibility and change policy

Start with a read-only audit of the actual upstream repository, supported interfaces, existing tests, rules, and baseline behavior. For code changes, preserve existing training behavior, add focused tests and documentation, and keep each change reviewable. Do not claim a PR or commit exists unless one has actually been created. GPU-specific validation requires accessible, authorized GPU hardware; CPU-only results cannot establish GPU performance.

## Workload priority

1. Model-weight loading and GPU snapshot/restore.
2. Storage and network paths, including distributed inference.
3. CPU/NUMA placement and host-to-device/device-to-device transfers.
4. Session latency and fleet utilization.

Prioritize based on repository fit, observability, controllability, and authorized resources; this ordering is not a claim about impact.

## Initial audit record (2026-12-11)

The canonical repository is `nshinde/datapath-doctor`. The provided local checkout at `Documents/datapath-doctor` was clean on `main`, matched `origin/main`, and was at commit `873c6ee63bc0d41e1fc264cea1ad1d7b4acbea7b` (`Refresh A100 validation follow-up`). An isolated branch, `research/experiment-evidence-schema`, holds the research charter/schema plus the first opt-in model-weight load instrumentation increment.

The project is a Python >=3.9 package at version 0.2.1, with `psutil` required and optional `torch`, `remote`, and `dev` dependencies. It contains ten independent rules (DPD-001 through DPD-010), an evidence-aware correlation engine, distributed input-rank analysis, SQLite run history, six synthetic demo scenarios, and 14 test modules covering models, rules, correlation, engine, collectors, scenarios, ranks, database, and reports. `tests/test_rules.py` includes positive/negative cases across the ten input-path rules and protects against an async-checkpoint false positive.

Baseline: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider` completed with **74 passed in 0.59s**. Running pytest without `PYTHONPATH=src` first failed collection because the source-layout package was not installed; no files were written by either invocation.

The README references two A100 result JSON artifacts. Their contents report 20-step baseline/fault/recovery runs on an A100-SXM4-40GB with PyTorch 2.7.0/CUDA 12.8: (1) a localhost HTTP/socket-backed 60 ms/read delay, and (2) Lambda attached-filesystem (virtiofs) contention using 32 jobs and 4 KiB random reads. These are repository-recorded results, not measurements performed or independently reproduced in this project session. `nvidia-smi` is unavailable in the execution environment; no GPU measurement, paid compute, or fault injection was attempted.

## Implementation checkpoint (2026-12-11)

Added `ModelLoadProfiler`, an opt-in wrapper around a caller-selected weight-loading operation. It records monotonic elapsed duration, a caller-provided source label and optional known payload size/format, and success or exception type. Exceptions are re-raised. The collector has no separate path field and does not retain exception messages; callers must use a non-sensitive source label. It adds no CUDA synchronization and does not establish when asynchronous transfers complete. Existing training samples and rules are unchanged. Unit tests use a deterministic fake clock and stand-in load call; they are synthetic software tests, not performance measurements.

Post-change validation: focused profiler tests **12 passed in 0.05s**; full suite **86 passed in 0.53s** with Python 3.12, `PYTHONPATH=src`, bytecode disabled, and pytest cache disabled. No GPU workload was run.

The checkout's README identifies the project as an input-path diagnostic engine for ML training. Extending into snapshot/restore, general GPU transfer paths, distributed inference, session latency, or fleet utilization requires separate scope and compatible evidence; it must not silently change or dilute the existing training diagnostics.
