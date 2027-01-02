# MatrixFlow Multi-Operating-System KVM Qualification

## Objective

Test whether MatrixFlow's Linux guest execution foundation is portable across mainstream Linux distributions before adding the MatrixFlow worker runtime. This is an OS compatibility and baseline qualification, not a MatrixFlow performance claim.

## Test matrix

Each OS runs as a separate full-system x86-64 guest under QEMU with hardware KVM acceleration on an Ubuntu 24.04 GitHub-hosted runner.

| Guest | Image | Initial login |
|---|---|---|
| Debian 12 | Official Debian Bookworm generic cloud image | debian |
| Ubuntu 24.04 LTS | Official Ubuntu Noble server cloud image | ubuntu |
| Fedora Cloud 45 | Official Fedora Cloud Base qcow2 | fedora |

All guests receive 2 vCPUs, 2 GiB RAM, an 8 GiB qcow2 virtual disk, virtio block/network devices, cloud-init provisioning, SSH access and a temporary unique SSH key. Fedora's downloaded image is checked against the SHA-256 published by the Fedora Project. Every image's computed SHA-256 is recorded in its report.

## Qualification checks

For each OS the workflow must:
1. Verify host `/dev/kvm` access and launch QEMU explicitly with `-accel kvm` (no TCG fallback).
2. Download and boot the distribution's official cloud image.
3. Complete cloud-init, create/configure the test user and establish SSH access.
4. Report OS release, kernel, virtual CPU/hypervisor identity and compiler/sysbench versions.
5. Run identical guest CPU, memory-write and virtio filesystem tests.
6. Run the same CPU baseline on the host runner.
7. Upload the benchmark report and serial console log, including on failure where possible.

The tests use the same vCPU/RAM/disk settings and workload duration. They are useful for boot, cloud-init, package, kernel, virtio and toolchain compatibility. They are not a rigorous cross-distribution performance ranking: image builds, package versions, first-boot activity and shared-host scheduling can affect results. Repeat runs are needed for performance conclusions.

## Why test multiple operating systems?

The goal is to avoid coupling MatrixFlow to one Linux distribution. A worker runtime should ideally build and operate on a stable Linux ABI and a small set of documented system dependencies. Debian/Ubuntu provide a closely related APT/glibc environment; Fedora adds a distinct RPM/DNF and SELinux-oriented environment. If all three boot and run the same native workload, we gain evidence for a portable Linux worker design.

## MatrixFlow runtime and OS boundary

The first runtime milestone is **not** a new MatrixFlow operating system or kernel. It means compiling/installing MatrixFlow's native worker and execution components as ordinary processes/services inside the guest OS. Linux continues to own boot, scheduling, memory protection, filesystems, networking, drivers and device access. MatrixFlow owns its higher-level task model: worker registration, routing, leases, dispatch, FP4/tensor/native workloads, telemetry and coordination.

A separate MatrixFlow kernel is a possible long-term research track, but it would require boot support, CPU/architecture bring-up, memory management, interrupts, scheduler, drivers (virtio, storage, network), filesystem, security and userspace ABI. It is not needed to coordinate multiple resources. The near-term recommended design is a MatrixFlow control plane and worker runtime on Linux, with Linux/KVM managing isolation and hardware access. MatrixFlow can allocate and coordinate multiple guests and hosts through explicit resource discovery and scheduling interfaces without replacing the host kernel.

## Pass criteria

A guest passes only when the full OS boots under verified KVM, cloud-init finishes, SSH works, the OS/kernel/toolchain are recorded, all three guest benchmarks complete, and artifacts upload. Any image URL, checksum, boot, provisioning, package or benchmark failure is reported separately; no OS is assumed to have passed before its workflow job completes.

## Workflow

`.github/workflows/matrixflow-multi-os-kvm.yml`

## Scope and safety

This workflow uses temporary GitHub-hosted runners, temporary guest disks and per-job SSH keys. It does not expose SSH externally, persist guest disks, alter the runner's host networking or kernel, or merge changes into main.


## Completed qualification — 2027-01-02

**Workflow run:** [53274465455](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455)  
**Result:** all three OS jobs passed. Each job verified hardware KVM, booted the guest, completed cloud-init and SSH provisioning, ran all guest benchmarks, emitted the completion marker and uploaded its report plus serial log.

| Guest | Guest CPU events/s | Host CPU events/s | Guest memory write | Virtio random read | Virtio random write | Result |
|---|---:|---:|---:|---:|---:|---|
| Debian 12 | 2,488.04 | 2,536.41 | 30,221.45 MiB/s | 246.33 MiB/s | 164.22 MiB/s | Pass |
| Ubuntu 24.04.5 LTS | 2,473.58 | 2,551.01 | 29,497.46 MiB/s | 208.52 MiB/s | 139.01 MiB/s | Pass |
| Fedora Linux 45 Cloud | 3,029.52 | 3,329.48 | 59,310.46 MiB/s | 6.65 MiB/s | 4.43 MiB/s | Pass |

The Fedora job ran on an AMD EPYC 9V74 host; Debian and Ubuntu ran on Intel Xeon 6975P-C hosts. These are separate shared hosted runners, not a controlled same-host distro comparison. The CPU results are close to their paired host baselines in each job, but do not support ranking distributions. The large memory and disk differences—especially Fedora's much lower file-I/O result—need repeated same-host runs and inspection of image/virtual-disk/cache behavior before drawing conclusions. These figures are smoke-test measurements, not stable performance characteristics.

### Uploaded evidence

- Debian: [report and serial log artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18456530788)
- Ubuntu: [report and serial log artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18455833108)
- Fedora: [report and serial log artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18456171601)

### Decision

The common KVM boot/provisioning/benchmark harness now works on Debian, Ubuntu and Fedora. This is enough to proceed with the next compatibility layer: build and run the same existing MatrixFlow native worker/runtime smoke workload inside all three guests, with identical inputs, deterministic output/checksum validation, and clear reporting of OS/kernel/compiler/runtime versions. Keep the CPU-only execution path. Do not begin a custom kernel yet; the Linux runtime approach remains the correct next engineering step. FreeBSD and Windows are later cross-kernel targets, not prerequisites for the first portable Linux worker.

**Still not proven:** MatrixFlow runtime portability, guest-to-guest networking, persistent VM state, controller/worker recovery, or any performance advantage from virtualization.


## Second-stage qualification — MatrixFlow runtime inside each guest

**Workflow:** [run 53274889966](https://github.com/pirateal/MatrixFlow/actions/runs/53274889966)  
**Result:** all three guest jobs passed the MatrixFlow runtime and native FP4 qualification in addition to the original KVM/OS checks.

Inside each guest, the workflow transfers the repository's existing `experiments/hardware_pool/` runtime, then runs:
- 9 worker-runtime tests covering inventory, lifecycle, bounded capabilities, FP4 validation, architecture-aware pool selection and default-deny behavior.
- 5 distributed-compute tests, including all 53 deterministic campaign tasks across FP4 vector operations, INT32 GEMM, Mandelbrot tiles, SHA-256, memory scan, prime sieve, sort, Monte Carlo and all 16 LUT2 truth-table functions. The workload outputs are checked against the runtime's reference results; repeatability and invalid-limit handling are also tested.
- A guest-side GCC build of `experiments/cache_circuits/fp4_logic_fabric.c` with `-O2 -std=c11 -Wall -Wextra -Werror`.
- Exhaustive correctness checks for all 16 LUT2 functions, 1,024 four-bit ALU combinations and the MF4-0 CPU program.
- Six input-size benchmark cases comparing scalar-reference and 64-lane bit-sliced outputs. Each pair must produce the same checksum.

| Guest OS | Python tests | Native C build | FP4/ALU correctness | Scalar/bit-slice checksums |
|---|---:|---|---|---|
| Debian 12 | 14/14 pass | pass | pass | 6/6 match |
| Ubuntu 24.04.5 LTS | 14/14 pass | pass | pass | 6/6 match |
| Fedora Linux 45 Cloud | 14/14 pass | pass | pass | 6/6 match |

The six matching 64-bit output checksums were identical across all three guests:

| Logical input bytes | Scalar and bit-sliced checksum |
|---:|---|
| 4,096 | `849a6848dab6cfb1` |
| 16,384 | `6153e7a7b1dc5404` |
| 65,536 | `8b41890e4ebbf454` |
| 262,144 | `ea7459509914b950` |
| 1,048,576 | `1435eaa34c8406b5` |
| 4,194,304 | `e92963d144aa0a28` |

Each OS job emitted `MATRIXFLOW_GUEST_RUNTIME_QUALIFICATION_PASS` and `MATRIXFLOW_NATIVE_FP4_C_QUALIFICATION_PASS`. The full test output and checksum lines are in the workflow's job logs. The downloadable per-OS artifacts still contain the OS/sysbench report and serial console log; they do not currently bundle the runtime test log.

### Interpretation

This is the first direct evidence that the existing MatrixFlow worker runtime and native FP4 C fabric compile and execute consistently inside Debian, Ubuntu and Fedora KVM guests. It verifies the same fixed workload suite and exact output checksums across all three distributions. It does not show that virtualization accelerates the workload, nor does it qualify persistent worker daemons, guest-to-guest routing, controller failover or production deployment.

**Next:** move from local guest runtime qualification to authenticated worker-to-controller registration and task dispatch over the already-established MatrixFlow reverse-link/Mux transport, keeping the service outbound-only and default-deny. Add persistence/reconnect tests after the guest networking path is proven. FreeBSD and Windows remain later cross-kernel targets.
