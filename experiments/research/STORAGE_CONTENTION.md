# Storage read contention experiment

## Proposed fault and safety boundary

The runner compares balanced baseline, fault, and recovery Qwen2.5-0.5B
startup trials from a local-ext4 model copy. A single helper issues aligned
4 MiB `O_DIRECT` reads from the dedicated 256 MiB research payload on the same
guest block device. Before each trial, the runner fsyncs and issues
`POSIX_FADV_DONTNEED` only for the model `.safetensors` file. It records the
target process's model-load `read_bytes` delta as an independent observation;
the advice itself is not treated as proof of eviction. The helper is pinned to
a CPU outside the two CPUs used by the model process and runs at nice 10. It
stops after at most 512 MiB read per trial or when the target exits. The target
is capped at 60 seconds, and helper cleanup sends TERM then KILL only to its
process group. No global cache drop, cgroup or block-device setting is used.
The per-trial payload traffic cap is 512 MiB; the cohort cap is 5 fault trials
(2.5 GiB total maximum). The existing A100 allocation is used without
extension.

Independent delivery checks will include helper `/proc/PID/io` `read_bytes`,
helper byte count, and before/after guest block-device read sectors. A trial
without corroborating block I/O will be retained and marked unverified. Model
phase timing alone will not be used to claim a storage cause. The first
completed cohort did not control cache state; the later runner records the
file-scoped advice and target read bytes. This experiment tests contention from
guest-visible direct reads; it does not represent attached virtiofs latency.
The supervisor and model child may use separate Python interpreters via
`--model-python`; on this A100, the persistent inference venv is the model
runtime while the isolated regression venv is used for pytest.

## Signal calibration

Before any contention trial, a single 4 MiB aligned direct read of the
dedicated payload returned 4,194,304 bytes. The reading process reported
4,194,304 bytes in `/proc/self/io` `read_bytes`; guest device `253:1` advanced
by 8,192 sectors and 8 read requests. The payload and model directory both
reside on `/dev/vda1` (ext4). This calibrates the guest-visible indicators for
the payload read; it does not establish the storage device's physical
identity, nor does it show that the model weights are uncached.

## A100 pilot result

The user approved the stated bound. The successful corrected cohort is
`5bab3d1c919f465fb72def7bafb0506d`, with two balanced randomized blocks
(seed 7302). All six Qwen2.5-0.5B startup runs completed. In both fault trials,
the helper returned success after exactly 536,870,912 direct-read bytes;
process `read_bytes` increased by the same amount and device `253:1` advanced
1,048,576 sectors. Both independent checks verified delivery. Baseline and
recovery block-sector deltas were zero. Model-weight cache state remains
unknown for this two-block cohort because it predates file-scoped cache
advice.

Model-load seconds, reported as median / MAD / range, were 4.0841 / 0.0229 /
4.0612–4.1069 at baseline, 4.0891 / 0.0122 / 4.0769–4.1013 under fault, and
4.0734 / 0.0108 / 4.0626–4.0842 in recovery. Within-block fault-minus-
baseline differences were +0.0401 s and -0.0300 s (median +0.0050 s, range
-0.0300 to +0.0401 s). The sample is too small for a general conclusion; it
does not show a consistent model-load increase from the delivered direct-read
contention. During both model-load phases the target process reported zero
`read_bytes`; system-wide CPU PSI `some` fractions were 0.1278 and 0.1280.
The data verify that direct reads reached the same guest block device, but do
not establish that storage contention delayed this cached model load or
support a storage root-cause diagnosis.

The corrected cohort consumed 1 GiB of helper reads. A prior five-block
unsuccessful cohort, `f9b25f3e164a46819c3f371160acf4b9`, is retained: all five
helpers read one 256 MiB pass, then failed at EOF because the helper did not
rewind before its second pass. Their model runs completed, but those trials
are invalid for the intended 512 MiB injection and are excluded from the
corrected cohort statistics. The two earlier setup failures
(`756f099f9c6a4289ac619c884ed21d23` and
`d42e0fa4ecb74c98b9fe9430346c54a9`) stopped before any injected reads. Total
direct-read traffic across the failed and corrected cohorts was approximately
2.25 GiB, below the approved 2.5 GiB cumulative maximum. The separate 4 MiB
calibration read is documented above.

Raw runs and summaries remain on the persistent filesystem under
`/lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/storage-contention/`.

## Replacement-instance cold-start preflight

On the replacement A100, the first baseline child completed all lifecycle
phases and generated one token, but the cohort supervisor's 30-second limit
expired while the child was finishing artifact inventory/validation. Its
manifest remains preserved in cohort `73f78c8b2b5648b591e4d5627ed38c00`; it is
not included in the balanced storage comparison. The model-load phase recorded
525,635,584 process `read_bytes`, and the model-ready time was 28.203 s. This
is direct evidence of substantial local file reads in that trial, not proof
that all model pages were cold. The runner now records per-file cache advice
and allows 60 seconds for startup and manifest completion.
