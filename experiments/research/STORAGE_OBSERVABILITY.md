# Guest-visible storage observability

## Signals and interpretation

The cache calibration runner creates a dedicated payload on each requested
mount, records mountinfo, and reads `/proc/self/io` before and after each
sequential read. `rchar` confirms bytes returned through read syscalls, while
`read_bytes` is task-attributed storage-fetch accounting. It also samples
`mincore` before and after reads and, when the mount maps to a guest block
device, samples that device's `/sys/dev/block/<major>:<minor>/stat` counters.
No one signal is treated as sufficient by itself. The runner reports
`unknown` unless all required positive checks agree.

`POSIX_FADV_DONTNEED` is applied only to the generated payload file, after a
completed write and `fsync`. This is advisory. The runner does not drop global
caches, evict unrelated files, or create contention. A warm label requires
resident guest pages before the measured read, low task `read_bytes`, and a
full `rchar` increment. A cold label requires low residency after the advice,
residency after the read, and task-attributed reads. These criteria describe
guest cache and fetch evidence; they do not reveal a remote host cache.

Mountinfo records mount type, source, mount options, and superblock options.
The runner does not infer DAX from absence of an option. FUSE tracepoint
availability is recorded separately because tracefs may not be mounted or
readable in a guest. PSI reports aggregate CPU, memory, and I/O stall pressure;
it is not per-process attribution. Device request latency is available only
when a corresponding guest block device and supported counters are exposed.

## A100 guest calibration

On the research VM, the persistent research path is a `virtiofs` mount with
`rw,nosuid,nodev,relatime`; the root filesystem is `/dev/vda1` ext4 with
`rw,relatime,discard,errors=remount-ro,commit=30`. The guest's
`/sys/fs/fuse/connections` directory is empty, trace event enumeration was
unavailable because tracefs was not exposed at the checked paths, and no
guest block device is associated with the virtiofs mount. Thus guest device
request latency and FUSE request trace correlation are unsupported here.
`/proc/self/io` and PSI are readable. PSI is system-wide; `read_bytes` is
available for task-scoped calibration but is not assumed to represent remote
host storage fetches on virtiofs.

An earlier same-file calibration found ext4 mincore fully resident before
and after reads. On virtiofs, mincore remained zero before and after a
complete 988 MB read. The dedicated-file run used 256 MiB payloads. On ext4,
per-file `POSIX_FADV_DONTNEED` was followed by 0/65,536 resident pages; the
read returned 256 MiB, task `read_bytes` increased by 256 MiB and mincore
reported 65,536/65,536 pages after the read. A following read had all pages
resident and zero task `read_bytes`. Both labels were verified for this
trial. On virtiofs, each read returned 256 MiB (`rchar` increased by that
amount), while `read_bytes` remained zero, mincore stayed at zero, and block
counters were unavailable. Its first and primed read times were 2.222 s and
0.137 s, but both cache labels remain `unknown`. This timing pair is not a
matched cold/warm or local/attached storage comparison. Zero mincore
residency is not evidence of cold storage. Attached cache state remains
unknown; report timings only alongside this uncertainty and the access
conditions.

Raw evidence and the run manifest are preserved in
`runs/cache-calibration/f84ef7b53d9a488c806b92ffe44ed99e/` under the
persistent research root. The payloads are dedicated to this run and can be
removed by deleting only the matching run-id directories beneath
`datapath-doctor-cache-calibration/` on each mount.

## Reproduction

Run from a clean committed checkout on the A100 guest:

```bash
python experiments/research/cache_calibration.py \
  --local-root /home/ubuntu/inference-research \
  --attached-root /lambda/nfs/datapath-doctor-research \
  --size-bytes 268435456 \
  --seed 1701 \
  --budget-authorization "<authorized allocation identifier>" \
  --output-root /lambda/nfs/datapath-doctor-research/inference-2026-12-29/runs/cache-calibration
```

Each run writes a manifest and raw JSON to a unique output directory. Payloads
are isolated beneath `datapath-doctor-cache-calibration/<run-id>/` on each
mount; remove only those directories when reclaiming space. Preserve manifests
and raw JSON. A calibration run is an observability check, not an inference
performance comparison or a fault-injection experiment.
