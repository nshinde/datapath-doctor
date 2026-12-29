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

## Authorization status

This fault has not run. It is intentionally a bounded but disruptive storage
load. Execution requires the user's approval of the limits above. No direct
read helper will be started before approval.
