# Explicit-read checkpoint loading benchmark

## Scope

This first runner times one local public safetensors checkpoint shard:
explicit file read, CPU deserialization, and optional transfer of all tensors
to one CUDA device. It is not a full model startup or inference benchmark.
It does not model mmap loaders, GPU-direct storage, object stores, model
construction, compilation, warmup or production scheduling.

It neither downloads weights nor changes system cache settings. Use an
authorized isolated host and budget, with adequate CPU/GPU memory. The input
byte limit is not a hard runtime or memory ceiling. A supervisor must enforce
those separately, and a killed process may leave a running manifest.
CPU-only runs exercise the workflow, not CUDA performance.

## Running

From a clean committed source checkout on the authorized machine:

```bash
python -m pip install -e '.[research,torch]'
python -m pip install safetensors
python experiments/research/run_weight_load.py \
  --weights /path/to/public-model-shard.safetensors \
  --model PUBLIC_MODEL_ID --model-revision EXACT_REVISION \
  --expected-sha256 CHECKPOINT_SHA256 \
  --device cuda:0 --cache-condition unknown \
  --max-bytes 1073741824 \
  --budget-authorization APPROVED_SCOPE_REFERENCE \
  --output-root /path/outside/repo
```

The capitalized values are required placeholders, not measured results or a
resource approval. Compute the digest independently; doing so immediately
before the benchmark may warm the page cache. Select a small public shard
within the input limit and record its exact source revision.

Each invocation creates a unique run directory with manifest.json and
raw.json. Raw phase records include host return time, explicit completion wait,
payload metadata, status and error class. The digest is checked after the read
and before deserialization. Manifest verification checks the raw artifact hash.
No metric from this runner is labeled a hardware counter. CPU initialization
and CUDA lazy initialization may precede measured phases: the transfer is
intentionally measured after setup, not end-to-end cold-start.

## Evaluation protocol

Begin with independently authorized CPU smoke tests, then repeat on one GPU
with a fixed checkpoint and software stack. Run each trial in a fresh process.
Do not claim cold/warm cache conditions without independent evidence. Record
the trial order, cache verification, storage type, driver, NUMA placement,
hardware topology, external monitoring and resource use in accompanying
artifacts. Do not pool trials across unlike configurations.

Before interpreting performance, add paired uninstrumented controls and
independent evidence (e.g. block I/O counters and CUDA events). Report per-run
observations and uncertainty; do not infer root cause from phase time alone.
No fault is enabled by this runner. More comprehensive environment capture,
automated aggregation, fault injection and real workload validation remain
separate increments.
