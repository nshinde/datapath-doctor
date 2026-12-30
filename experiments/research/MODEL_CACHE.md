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

## A100 result

Five randomized pairs completed for Qwen2.5-0.5B revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`. The 988,097,824-byte
`model.safetensors` file had SHA-256
`88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`.
For all five cold trials, pre-load residency was exactly 0% and post-load
residency 100%. For all five warm trials, both pre-load and post-load
residency were 100%. During model load, process `read_bytes` was
988,098,560 B in every cold trial and 0 B in every warm trial. This independent
process counter corroborates the mincore state for this ext4 workload.

Model-load wall median/MAD/range was 4.268/0.032/4.236–4.405 s cold and
3.714/0.033/3.572–3.748 s warm. Paired cold-minus-warm was +0.553 s
(MAD 0.056, range +0.497–+0.833 s); every pair was slower in the cold state.
Readiness elapsed medians were 14.056 s cold and 13.554 s warm, but paired
readiness differences ranged from -0.527 to +3.890 s. First-token medians
were 19.587 and 19.608 ms; paired differences ranged from -0.889 to
+0.435 ms. The controlled effect is localized to model-load time; the
end-to-end readiness spread and first-token overlap do not support assigning
those lifecycle phases to page cache.

All ten 0.5B child manifests validated. Cohort
`2749bd9a66a2462d951c79df61c462b9` summary SHA-256 is
`1fef3dddd9e2be18c956232076a3e98b1172dffe39e784c2f5f18630a95cd0d3`.
The initial direct-script launch failed before creating a cohort because the
runner could not import its sibling calibration module. It did not start a
model workload or change cache state. Its observed traceback is preserved at
`/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache/failed-launch-import/`
on persistent storage. The import fix and direct-script regression test were
committed before the successful retry.

The same five-pair protocol completed on Qwen2.5-7B revision
`d149729398750b98c0af14eb82c78cfe92750796`, whose four local-ext4 weight
shards total 15,231,271,888 B. Every cold trial had 0% residency before and
100% after model load; every warm trial had 100% before and after. Process
`read_bytes` was 15,231,279,104 B in each cold model-load phase and zero in
each warm phase. Cold/warm model-load median/MAD/range was
9.377/0.054/9.267–9.633 s and 5.002/0.037/4.966–5.237 s. Paired
cold-minus-warm was +4.333 s (MAD 0.193, range +4.126–+4.631 s); all five
pairs were slower cold. Readiness paired differences ranged +4.133–+10.168 s,
while first-token differences ranged -0.735–+0.732 ms and overlap zero.
Again, the weight-cache effect is localized to model loading. Summary SHA-256
is `af792019a787d056e853c7e6a44042fc1db1829140141b4b2873e9ea5c0d806f` for
cohort `b956acf902954f8ea69d81a7136ac730`; all ten child manifests and log
hashes validated.

## Held-out 0.5B diagnostic evaluation

Development used only the five warm trials from cohort
`2749bd9a66a2462d951c79df61c462b9`. Its healthy model-load band was median
3.714 s, MAD 0.033 s, multiplier 3.5; the healthy normalized process-read
median and MAD were both zero. The independent cohort
`19263835f6cf4faba959f147e7d186b5` contributed five verified cold positives
and five verified warm controls. The phase-only baseline used the frozen
robust model-load band. The independent read threshold used the maximum
healthy normalized `read_bytes` value. The evidence rule required both an
elevated model-load phase and an elevated normalized process-read signal.

| Method | TP | FP | TN | FN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase timing only | 5 | 0 | 5 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |
| Independent read threshold | 5 | 0 | 5 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |
| Evidence engine | 5 | 0 | 5 | 0 | 1.00 | 1.00 | 1.00 | 0.00 |

The engine's top-1 localization accuracy was 1.00, overall abstention rate
0.50, and positive abstention rate 0. The perfect-score block-bootstrap
intervals were degenerate. The engine matched the simpler methods and showed
no incremental advantage. This five-positive holdout supports the rule only
for this model, local-ext4 treatment and A100 guest. Online detection latency
was not measured. Evaluation JSON SHA-256 is
`bcf7d13c15b463b7b4dba515baed864dfffb6b084164c490e001f60240a2a4bf` at
`/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache-holdout/19263835f6cf4faba959f147e7d186b5/evaluation.json`.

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

The 7B replication uses model directory
`/home/ubuntu/inference-research/models/Qwen2.5-7B`, identifier
`Qwen/Qwen2.5-7B`, revision
`d149729398750b98c0af14eb82c78cfe92750796`, seed 73029, and output root
`.../runs/model-cache-7b`.

The independent 0.5B holdout uses the same command with seed 73030 and output
root `.../runs/model-cache-holdout`. Evaluate it against the development
cohort with:

```bash
python experiments/research/model_cache_evaluation.py \
  --development /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache/2749bd9a66a2462d951c79df61c462b9 \
  --holdout /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache-holdout/19263835f6cf4faba959f147e7d186b5 \
  --output /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/model-cache-holdout/19263835f6cf4faba959f147e7d186b5/evaluation.json
```
