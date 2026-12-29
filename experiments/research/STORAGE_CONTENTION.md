# Storage read contention experiment

## Proposed fault and safety boundary

The next cohort will compare balanced baseline, fault, and recovery Qwen2.5-
0.5B startup trials from the existing local-ext4 model copy. A single helper
will issue aligned 4 MiB `O_DIRECT` reads from the dedicated 256 MiB research
payload on the same guest block device. The helper is pinned to a CPU outside
the two CPUs used by the model process and runs at nice 10. It will stop after
at most 512 MiB read per trial or when the target exits. The target is capped
at 30 seconds, and helper cleanup sends TERM then KILL only to its process
group. No global cache drop, cgroup or block-device setting change is used.
The per-trial payload traffic cap is 512 MiB; the cohort cap is 5 fault trials
(2.5 GiB total maximum). The existing A100 allocation is used without
extension.

Independent delivery checks will include helper `/proc/PID/io` `read_bytes`,
helper byte count, and before/after guest block-device read sectors. A trial
without corroborating block I/O will be retained and marked unverified. Model
phase timing alone will not be used to claim a storage cause. Cache condition
for model weights remains unknown. This experiment tests contention from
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

## Authorization status

This fault has not run. It is intentionally a bounded but disruptive storage
load. Execution requires the user's approval of the limits above. No direct
read helper will be started before approval.
