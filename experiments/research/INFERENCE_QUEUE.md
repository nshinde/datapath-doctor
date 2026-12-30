# Bounded inference queue experiment

`run_inference_queue_cohort.py` uses Qwen2.5-0.5B as a single loaded model
behind one process-local FIFO worker and two client threads. Within each
randomized block, baseline and recovery arrivals are separated by 300 ms;
burst arrivals start from a barrier. The workload holds GPU count, prompt,
decoding and worker count constant. This measures application queueing; it is
not a production serving scheduler or a storage/CPU/memory fault.

For each request the runner records enqueue, dequeue and completion-derived
queue wait, service wall time and end-to-end latency. CUDA events bracket the
one-token forward/generation interval and completion is synchronized before
recording it. Report device execution separately from host queue and completion
times. `outstanding_requests_ahead_at_enqueue` is reconstructed from enqueue
and completion timestamps; it counts accepted earlier requests that had not
completed when the request arrived. Each request must return one token. Five
blocks produce 30 requests and
preserve individual trial records plus a cohort raw file. Failed trials remain
in the run directory.

The only treatment is two simultaneous arrivals to the single FIFO worker.
Isolation is one model process, one GPU worker, two client threads and a queue
capacity of two. Processes exit after the cohort; no system or cgroup settings
change. A 300 ms spacing condition is an application-level control whose
no-queue behavior must be verified from observed queue waits in the results.

Example on the A100:

```bash
PYTHONPATH=src /lambda/nfs/datapath-doctor-research/inference-2026-12-29/.venv/bin/python \
  experiments/research/run_inference_queue_cohort.py \
  --model-dir /home/ubuntu/inference-research/models/Qwen2.5-0.5B \
  --model-revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --repetitions 5 --seed 9721 \
  --budget-authorization "user-authorized bounded inference queue experiment" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/inference-queue
```

Do not claim diagnostic accuracy from this workload alone. The arrival schedule
defines a known application queue condition. It does not independently
establish hardware saturation or identify a GPU/storage root cause.
