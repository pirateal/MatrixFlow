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
