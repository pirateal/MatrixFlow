# MatrixFlow KVM OpenZFS storage lab

## Purpose

Qualify OpenZFS storage behaviour inside an isolated Ubuntu 24.04 KVM guest. This is an OpenZFS-on-Linux test, not an Oracle Solaris test. It exercises ZFS storage primitives that are also central to Solaris-derived systems.

Branch: `matrixflow-kvm-zfs-storage-lab-v1` (isolated; `main` is untouched).

Workflow: [MatrixFlow KVM OpenZFS storage lab](../.github/workflows/matrixflow-kvm-zfs-storage-lab.yml).

## Topology

- GitHub Actions Ubuntu 24.04 host with KVM acceleration.
- One Ubuntu 24.04 guest, 4 vCPUs and 6 GiB RAM.
- Four separate 3 GiB QCOW2 data disks in addition to the guest OS disk.
- `tank`: two-disk ZFS mirror.
- `backup`: independent single-disk ZFS pool used as a replication destination.
- One ext4 virtual disk used as a basic filesystem I/O comparison.
- All disks are disposable virtual disks backed by the runner's temporary workspace.

This is a single-host virtual storage test. It does not establish physical-disk fault tolerance, multi-host replication, or production durability.

## Qualification steps

1. Install `zfsutils-linux` and load the ZFS kernel module inside the guest.
2. Create a mirrored pool and a separate destination pool.
3. Create a dataset with LZ4 compression, checksums, and 128 KiB record size.
4. Write a 128 MiB random payload and record SHA-256.
5. Snapshot, mutate the file, roll back, and verify the original hash.
6. Send the snapshot to the independent pool with `zfs send | zfs receive`; verify the received file hash.
7. Offline one mirror member, verify the payload remains readable, bring the member online, wait for resilver, and scrub.
8. Compare sequential fio read/write performance on the ZFS mirror and ext4 virtual disk.
9. Preserve logs, pool status, fio JSON and serial console output as a GitHub Actions artifact.

## Interpretation limits

- A one-run fio comparison is a workload sample, not a universal ZFS-versus-ext4 ranking.
- QCOW2, the runner filesystem, QEMU caching, and host CPU contention influence measured performance.
- The mirror test verifies continued access with one virtual member offline; it does not simulate physical controller, host, or power failure.
- The independent pool replication test is local to one guest and one host. It is not yet network replication between MatrixFlow nodes.
- A scrub verifies readable blocks against stored checksums; automatic repair requires redundant valid copies.
- No real user data or host block devices are used.

## Next steps if this passes

- Add incremental snapshot replication over the MatrixFlow authenticated transport.
- Measure snapshot send/receive throughput and recovery after guest restart.
- Test quota/reservation isolation for separate worker datasets.
- Compare ZFS ARC behaviour with MatrixFlow cache-resident execution.
- Evaluate an illumos/FreeBSD guest separately to compare Solaris-family ZFS implementations.


## Completed qualification — 2027-01-02

- Workflow run: [53291724015](https://github.com/pirateal/MatrixFlow/actions/runs/53291724015) — **success**.
- Artifact: [matrixflow-kvm-openzfs-results](https://github.com/pirateal/MatrixFlow/actions/runs/53291724015/artifacts/18463935325) (ID `18463935325`).
- Guest: Ubuntu 24.04, Linux 6.8.0-155-generic.
- OpenZFS userland and kernel module: 2.2.2-0ubuntu9.5.
- Guest boot, package install, and ZFS module load passed.
- Both `tank` (two-device mirror) and `backup` (separate single-device pool) reached ONLINE with no known data errors.
- Wrote 134,217,728 bytes (128 MiB); source SHA-256: `fc418a29e68d96fa1af4f65403f6aadeb2e9fe58795e2508e69d9f61c9ebb878`.
- Snapshot, deliberate file mutation, rollback, and restored-file hash verification passed.
- `zfs send | zfs receive` into the independent pool passed; destination file SHA-256 matched source.
- Offlined one mirror member and successfully read/verified the payload; brought it online again.
- Scrub completed with 0 bytes repaired, 0 errors; pool reported no known data errors.

### fio sample (one short run)

| Filesystem target | Sequential write | Sequential read |
|---|---:|---:|
| ZFS two-disk mirror | 64.58 MiB/s | 6,632.17 MiB/s |
| ext4 single virtual disk | 164.69 MiB/s | 342.58 MiB/s |

These figures are not an apples-to-apples filesystem ranking. The read result for ZFS is far above plausible backing-device throughput and is likely dominated by ARC/cache effects and the virtualized test path; the `direct=1` fio setting does not make this virtualized ZFS-vs-QCOW2 comparison a reliable physical-device measurement. ZFS write throughput was lower in this particular sample. Repeat with larger datasets than ARC, multiple runs, controlled cache conditions, and equivalent redundancy before drawing performance conclusions.

### Qualification conclusion

**OpenZFS core storage behaviour passed in an Ubuntu KVM guest.** This validates pool creation, mirrored availability after one virtual member is offlined, snapshot rollback, local pool-to-pool send/receive, and clean scrub in this test environment.

It does **not** validate network replication between MatrixFlow nodes, host/power failure recovery, physical disk failure, or Oracle Solaris/illumos compatibility. The test is an OpenZFS-on-Linux qualification.
