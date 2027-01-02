# MatrixFlow KVM mixed-OS cluster laboratory

Branch: `matrixflow-kvm-os-cluster-lab-v1` (based on the KVM performance lab; main untouched).

## Initial guest matrix

| Guest | OS | Purpose |
|---|---|---|
| 0 | Ubuntu Server 24.04 | General-purpose reference |
| 1 | Debian 13 | Lean general-purpose node |
| 2 | Fedora Cloud 44 | Newer kernel/userspace comparison |
| 3 | Alpine Linux 3.25.1 | Minimal guest footprint |

Four guests run on one Ubuntu GitHub Actions runner, each with 2 vCPUs and 2 GiB RAM. The guests share the runner's four logical CPUs, RAM and physical storage. This is a single-host virtual cluster experiment, not four physical hosts.

## Tests

- Boot, cloud-init, SSH and OS inventory.
- Distributed Mandelbrot: 1024x1024 image split into four disjoint 256-row partitions; each guest computes one partition concurrently. Host checks complete pixel coverage and records per-partition SHA-256 and execution time.
- Distributed storage replica fan-out: coordinator sends a 32 MiB random payload to each guest's independent QCOW2-backed filesystem using SCP; each replica is checked against the source SHA-256.

The first storage test is coordinator-relayed replication. It does not yet prove direct peer transfer, distributed consensus, erasure coding, or recovery after node loss. The compute workload is embarrassingly parallel; it does not yet test cross-partition dependencies or MatrixFlow FP4 execution.

## Interpretation

- Results compare guest compatibility and overhead under shared-host contention, not physical multi-host scaling.
- QCOW2 disks share the runner's underlying storage device.
- One run is exploratory; repeat before ranking OS choices.
- Image URLs track upstream cloud image releases.

## Follow-on work

1. Add a communication-heavy stencil/reduction with boundary exchange.
2. Add authenticated direct peer replication instead of coordinator SCP fan-out.
3. Test node loss, replica repair, persistence and controller failover.
4. Add FreeBSD with a verified official cloud image and separately benchmark ZFS snapshots and send/receive.
5. Evaluate Proxmox as a hypervisor management platform, not as a peer guest OS.
