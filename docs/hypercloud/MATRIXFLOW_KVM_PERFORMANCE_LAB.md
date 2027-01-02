# MatrixFlow KVM Performance Lab

Branch: `matrixflow-kvm-performance-lab-v1`

This experiment measures how one four-logical-CPU Linux host schedules sixteen KVM guest vCPUs, and how four independent virtio/QCOW2 guest disks perform under concurrent load.

## Scope

- Four Ubuntu 24.04 guests, each configured with 4 vCPUs and 1.5 GiB RAM.
- All QEMU vCPU and emulator threads are pinned to the host's four logical CPUs (0-3); guests therefore share the same host CPU pool.
- CPU workloads run concurrently on all four guests with 1, 2, 4, and 8 sysbench threads per guest (4, 8, 16, and 32 runnable guest workload threads).
- Each guest has its own QCOW2 overlay backed by one common Ubuntu cloud image.
- Concurrent fio tests exercise each guest's independent virtio disk using sequential write, sequential read, and random mixed I/O.
- QEMU thread affinity is inspected per Linux task, not just on the main QEMU PID.
- Artifacts include host inventory, cgroup CPU quota, guest serial logs, per-guest sysbench output and fio JSON output.

## Interpretation

Sixteen configured guest vCPUs do not create sixteen physical CPUs. The host has four logical CPUs, and all guest execution competes for those four CPUs. Oversubscription may improve utilisation when guests are intermittently idle, but can increase latency and reduce per-task throughput when all guests are CPU-bound.

The CPU scenarios use a fixed 15-second interval per guest and are executed one scenario at a time. Compare aggregate sysbench events/sec across all four guests, not only the guest's individual result. The runner's CPU quota and host inventory must be considered when interpreting results.

The disk tests use separate guest QCOW2 overlays stored on the same host filesystem/device. These are not four independent physical disks. Concurrent results measure the combined virtualised storage stack and shared host storage contention. fio JSON records should be preferred over rounded console summaries for detailed analysis.

This workflow does not test shared writable disk images, VirtioFS, NFS or distributed storage. Those require separate correctness and isolation tests; attaching one ordinary writable QCOW2 image to multiple guests concurrently is unsafe.

## Reproduction

The GitHub Actions workflow `.github/workflows/matrixflow-kvm-performance-lab.yml` provisions the guests and uploads the `matrixflow-kvm-performance-lab` artifact.

## Safety and scope

- Experimental branch only; `main` is not modified.
- No GPU or CUDA use.
- No language models are downloaded.
- Guests use a private Linux bridge and host NAT for package installation.
- Guest networking and internet access are not the subject of this benchmark.
