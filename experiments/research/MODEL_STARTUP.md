# Public model startup and first token

`run_model_startup.py` times a local, revision-pinned public model and tokenizer
on one CUDA device. It performs no download, cache eviction, fault injection,
compile, or snapshot restore. Prepare the model outside the timed run and keep
the exact public revision with the artifacts.

Install the research, PyTorch and Transformers dependencies in an isolated
environment. On hosts that already provide a compatible CUDA-enabled PyTorch,
reuse that installation rather than downloading a second CUDA stack. For
example, install `transformers>=4.50,<5` and `safetensors` alongside the
project's research extras.

```bash
python experiments/research/run_model_startup.py \
  --model-dir /path/to/local/model \
  --model Qwen/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --device cuda:0 --dtype float16 \
  --budget-authorization APPROVED_SCOPE_REFERENCE \
  --output-root /persistent/research-runs
```

Run one trial per fresh process. The model directory must contain the pinned
configuration, tokenizer and safetensors weights. The runner records hashes
and sizes of its top-level files after the measured phases, then writes
`manifest.json` and `raw.json` under a unique run directory. Keep the model
directory and output root outside the source checkout. Failed runs retain a
failure manifest and must remain in the trial ledger.

The measured stages are tokenizer load, model load on CPU, CUDA initialization,
model transfer with a synchronization completion callback, warmup, and one
first-token request. The first-token latency includes tokenization, moving the
request tensors to CUDA, greedy generation of one token and a CUDA synchronize.
One warmup request precedes the measured request. It does not represent a cold
first request, a serving scheduler, multi-session concurrency, streaming token
latency, or a model server's readiness probe.

The cache condition is always `unknown`: the runner neither changes nor
independently verifies page-cache state. Wall-clock intervals are software
measurements, not physical storage or GPU counters. Compare them with
independent system evidence before attributing a bottleneck. This workload
does not measure compile-cache performance, pageable versus pinned controls,
checkpoint restoration, instrumentation overhead or diagnostic accuracy.

After at least five trials from matching manifests, validate and summarize the
cohort with:

```bash
python -m datapath_doctor.model_startup_analysis \
  --schema experiments/research/experiment-record.schema.json \
  --runs /persistent/research-runs/*/manifest.json
```

The summary retains run IDs and raw checksums and reports median, MAD and range
for each stage and the end-to-end first-token interval. It makes no root-cause
or statistical-significance claim.
