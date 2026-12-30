# Verified model-weight cache experiment

This cohort measures the Qwen model-load phase after establishing cold or warm
guest page-cache state for the model's local-ext4 safetensors files. It uses
the startup runner's synchronization marker: the child imports the framework
and loads the tokenizer, writes a marker immediately before model loading,
then waits. The parent changes residency only for the listed weight files,
checks mincore for every file, and releases the child. No global page-cache
drop, attached-filesystem access, or unrelated-file operation occurs.

Cold setup issues file-scoped `POSIX_FADV_DONTNEED` to every weight file and
requires no file to exceed 1% resident pages before release. Warm setup reads
every weight file with 8 MiB chunks and requires every file to be at least 99%
resident. `mincore` is used here only for local ext4, where the signal was
calibrated against dedicated files. Cache labels remain `unknown` if the
pre-load state fails its condition. The child records process `read_bytes`
over model load as corroborating telemetry, not as the cache-state gate.
Pre-load and post-load residency, setup bytes, process I/O, model-load timing,
readiness, and first-token latency are retained for each trial.

Five randomized paired blocks are used by default. Each child has a 240 second
cap and a 120 second synchronization-marker cap. Failed setup or child runs
remain in the cohort. Paired distributions include only complete blocks where
both conditions were independently verified. The procedure is scoped to one
model's local-ext4 files and is not a local-versus-virtiofs comparison.

## Reproduction

```bash
python experiments/research/run_model_cache_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model Qwen/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 5 --seed 73028 \
  --budget-authorization "user-authorized A100 inference research" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache
```
