# HyperCloud Virtualization — Initial Qualification Results

**Date:** 2027-01-01  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Workflow:** `MatrixFlow HyperCloud Virtualization Probe`  
**Run:** [53134870606](https://github.com/pirateal/MatrixFlow/actions/runs/53134870606)  
**Result:** success on both Ubuntu architectures

## Test results

The read-only probe and seven unit tests ran on each runner. Both jobs completed successfully and uploaded JSON capability artifacts.

| Evidence | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---:|---:|
| Runner image | ubuntu-24.04 | ubuntu-24.04-arm |
| Architecture | x86_64 | aarch64 |
| Reported memory | ~16.76 GB | ~16.72 GB |
| CPU virtualization flags | vmx | none reported |
| `/dev/kvm` present | yes | no |
| `/dev/kvm` character device | yes | no |
| `/dev/kvm` accessible to job | no | no |
| Matching QEMU system binary | no | no |
| libvirt client/socket | no | no |
| Qualified mode | unavailable | unavailable |
| Unit tests | 7/7 passed | 7/7 passed |

### Interpretation

- The x86-64 hosted runner exposes a KVM character device but does not permit the workflow process to access it. The `vmx` CPU flag alone is not sufficient to launch KVM guests.
- The ARM64 hosted runner does not expose `/dev/kvm`. Installing QEMU cannot create the missing host KVM capability.
- Neither runner has a matching QEMU system emulator or libvirt client/socket preinstalled.
- Both remain fully usable as ordinary HyperCloud compute workers. VM capability is an optional worker capability and must not affect ordinary worker health.
- No hypervisor packages were installed and no host settings or services were changed by this qualification.

## Initial workflow evidence

Run [53134870606](https://github.com/pirateal/MatrixFlow/actions/runs/53134870606) completed successfully:
- x86-64 job: seven unit tests passed; host probe succeeded; JSON capability artifact uploaded.
- ARM64 job: seven unit tests passed; host probe succeeded; JSON capability artifact uploaded.

## Initial decision

Do not claim persistent KVM/libvirt VM hosting on the current GitHub-hosted workers. Proceed with disposable, architecture-matched QEMU TCG experiments, clearly distinguishing software emulation from KVM.

## Safety and scope

The initial probe was read-only. It did not modify host settings, load modules, create bridges, or change the existing worker service. No changes were made to `main`; no pull request or merge was created.


## 2027-01-01 follow-up — replicated checkpoints and full lifecycle requalification

**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** successful on Ubuntu x86-64 and ARM64; `main` remains untouched.

### Verified results

- [Checkpoint replication qualification — run 53143387193](https://github.com/pirateal/MatrixFlow/actions/runs/53143387193): both architecture jobs passed. The dedicated replication suite passed all six tests on each architecture.
- [Full VM qualification — run 53143496178](https://github.com/pirateal/MatrixFlow/actions/runs/53143496178): both architecture jobs passed compilation, typed VM/lifecycle tests, durable command queue and worker adapter tests, checkpoint/replication tests, dashboard and bearer API tests, HardwarePool/fabric tests, and the guest lifecycle smoke test.
- The full qualification emitted `MATRIXFLOW_HYPERCLOUD_REMOTE_VM_COMMAND_START_GUEST_RECOVER_STOP_PASS` on both architectures.
- Follow-up documentation/qualification runs [53143443705](https://github.com/pirateal/MatrixFlow/actions/runs/53143443705) and [53143473994](https://github.com/pirateal/MatrixFlow/actions/runs/53143473994) also passed on both architectures.

### Replicated checkpoint coverage

The dedicated tests create a 1 MiB + 73 byte VM checkpoint, store it on a source node, replicate it to two distinct storage nodes, verify both SHA-256 digests, download both copies and compare the restored bytes. They also verify idempotent retries, reject conflicting reuse of a command ID, reject digest mismatches, reject non-VM blobs, and reject invalid replica placement.

The replication coordinator persists receipts in SQLite and uses the existing authenticated Mux storage client interface. The controller now starts a background reconciler in its existing eight-worker pool-controller lifecycle. The reconciler scans completed checkpoint commands, selects two online standby workers, skips completed receipts, and retries deferred or failed placements with cooldowns. The controller reconciliation function is exercised with isolated Mux-backed storage nodes; a full live worker-outage/replica-restore scenario remains future qualification.

### Controller-driven replication qualification

- [Controller replication integration — run 53143861260](https://github.com/pirateal/MatrixFlow/actions/runs/53143861260): full qualification passed on both x86-64 and ARM64.
- Both jobs passed the controller tests for deferring when two replica peers are unavailable and replicating a completed checkpoint to two standby workers.
- Both emitted `MATRIXFLOW_VM_CHECKPOINT_REPLICATED` with the same checkpoint SHA-256 (`6ea5596a294db9fd689d0572e1b8445af1766a33b059699b786bd56fa96a81f7`) and two verified replica acknowledgements for a 1 MiB test checkpoint.
- The controller's replication supervisor is wired into the existing pool-controller lifecycle in `experiments/hardware_pool/pool_fabric.py`; it reuses the existing worker Mux streams and HardwarePool registry rather than creating a second network or worker registry.

### VM execution boundary

The end-to-end guest test uses architecture-matched QEMU **TCG software emulation**. It queues VM creation and stop commands, starts the minimal BusyBox guest, observes its serial running marker, recreates the manager/executor to verify recovery of the running VM, then stops the guest through a second leased command.

This is not KVM acceleration or persistent VM hosting. Hosted-runner KVM remains unavailable to the workflow. The guest image and writable disk remain local to the disposable CI job.

### Remaining engineering work

1. Exercise the background replication supervisor against real remote workers while workers join, disconnect and reconnect during placement.
2. Add controller-scheduled restore/boot from a verified replica after source-worker loss.
3. Qualify restart/recovery across a controller process restart and a worker disappearing during replication, including partial-replica cleanup/retry.
4. Keep guest networking and public exposure disabled until authenticated routing and isolation are separately qualified.

## 2027-01-02 follow-up — checkpoint replica dashboard telemetry

**Qualification:** [full run 53144592699](https://github.com/pirateal/MatrixFlow/actions/runs/53144592699) passed on Ubuntu x86-64 and ARM64.

- 110 tests passed on each architecture (220 total test executions).
- Both jobs passed checkpoint export, replication, controller reconciliation, dashboard/API telemetry, HardwarePool regressions and the real queued QEMU guest lifecycle.
- Both emitted `MATRIXFLOW_VM_CHECKPOINT_REPLICATED` for a 1 MiB checkpoint with two verified peer acknowledgements.
- Both emitted `MATRIXFLOW_HYPERCLOUD_REMOTE_VM_COMMAND_START_GUEST_RECOVER_STOP_PASS`.
- The dashboard and `/api/vms` endpoint now expose completed checkpoint receipts, source VM/image, guest architecture, replica worker identities, each peer's current online/role state, disk size and SHA-256 prefix.
- Missing checkpoint replication tables remain a valid not-yet-configured state; the dashboard does not invent checkpoint records.

### Next engineering step

Implement typed restore-from-replica commands. A restore must be pinned to a worker that actually holds a verified replica, enforce matching guest architecture and an installed allowlisted kernel/initramfs image, create a new VM identity, verify the restored disk before QEMU start, and update VM inventory only after guest startup succeeds. Then qualify source-worker loss during replication and controller restart during restore. Guest networking remains disabled.

## 2027-01-02 follow-up — full Debian 12 guest booted with hardware KVM

**Branch:** `matrixflow-linux-kvm-guest-benchmark-v1`  
**Workflow:** [MatrixFlow Linux KVM Guest Boot and Benchmarks](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-linux-kvm-guest.yml)  
**Successful run:** [53273686257](https://github.com/pirateal/MatrixFlow/actions/runs/53273686257)  
**Artifact:** `matrixflow-linux-kvm-guest-report` (uploaded successfully)  
**Result:** all workflow steps passed, including KVM verification, Debian boot, guest provisioning, SSH access, benchmarks, report/serial-log upload and cleanup.

### What is now proven

A complete Debian 12 x86-64 cloud guest boots under QEMU with **hardware KVM acceleration** on a GitHub-hosted Ubuntu 24.04 x86-64 runner. The guest has its own Linux 6.1 kernel, root filesystem, systemd userspace, SSH service and user account. The workflow verifies the KVM backend and fails rather than silently falling back to TCG.

Configuration:
- Host runner CPU: AMD EPYC 9V74 80-Core Processor.
- Guest CPU: AMD EPYC 9V74 80-Core Processor, exposed through KVM.
- Guest allocation: 2 vCPUs, 2 GiB RAM, 8 GiB qcow2 virtual disk.
- Virtual devices: virtio block and virtio network.
- Networking: QEMU user-mode network with SSH forwarded to host loopback.
- Guest packages: OpenSSH, sysbench and build-essential.
- The guest was provisioned, accessed over SSH, benchmarked and shut down by the workflow.

### Successful run 53273686257 — measured results

| Test | Guest | Host |
|---|---:|---:|
| sysbench CPU, 2 threads, 15 s | 3,297.86 events/s | 3,335.21 events/s |
| sysbench memory write | 58,331.87 MiB/s | not measured |
| virtio disk random read | 82.58 MiB/s | not measured |
| virtio disk random write | 55.05 MiB/s | not measured |
| virtio disk random reads/s | 5,285.03 | not measured |
| virtio disk random writes/s | 3,523.35 | not measured |

The guest CPU result was approximately **98.9% of the host result** in this single paired run (about 1.1% lower). This indicates low measured overhead for this particular CPU microbenchmark, not that the guest is faster than the host or than a GitHub runner. The host is the GitHub-hosted runner; KVM is running on that same runner. More repeated, controlled runs are required before making general performance claims.

The memory figure is the sysbench write test's reported throughput, not a validated DRAM bandwidth measurement. Disk figures are guest-side virtio/qcow2 measurements and should not be treated as bare-metal storage performance.

### Fix found during qualification

The first successful boot/benchmark run (53273307652) completed the guest tests but failed artifact upload because QEMU created the serial log as root. The harness was changed to run as the runner user and elevate only QEMU, set serial-log permissions for artifact collection, and make PID cleanup more defensive. The follow-up run 53273686257 passed the artifact upload and cleanup steps. Its report and serial log were both uploaded.

### Why retain this execution model

The KVM guest is valuable as a **managed, isolated Linux execution environment**, not as a faster replacement for the underlying runner CPU. Compared with running arbitrary benchmark commands directly on a shared CI host, a guest can provide:
- A separately booted Linux kernel and userspace with a controlled OS image.
- A defined virtual CPU, memory, disk and network device configuration.
- A guest boundary for testing isolation, service deployment and OS-level behavior.
- A reproducible image that can later be versioned, cloned, checkpointed and restored when persistent storage is added.
- A practical host for MatrixFlow runtime installation, compilation, services and worker agents.
- A foundation for multiple guest workers with independent OS environments and controlled virtual networking.

**Important current limitation:** this CI guest is temporary. Its qcow2 image, SSH key and guest state are created in the workflow's temporary workspace and are discarded when the job ends. Persistent disks, restart/recovery, externally reachable management, multi-guest scheduling and production security hardening are not yet implemented or qualified. The successful test demonstrates a usable Debian VM during the job, not yet a persistent always-on server.

### Updated project decision and next work

Promote the QEMU+KVM Debian guest path to the preferred near-term Linux worker prototype, while retaining the existing native MatrixFlow VMM as a separate lower-level development track. Do not replace ordinary runner execution or claim a speed advantage based on this test.

Next:
1. Add a reproducible guest image build and versioning path.
2. Implement persistent qcow2 storage and safe lifecycle/recovery across runner/job restarts.
3. Install/build the existing MatrixFlow C runtime and selected CPU-only workloads inside the guest.
4. Compare native-host and KVM-guest conventional workloads, then MatrixFlow workloads, using repeated trials, identical inputs, checksums and full end-to-end overhead.
5. Add controlled guest-to-guest networking and multiple guest workers after single-guest persistence and isolation are qualified.

No changes to `main`; no PR or merge created.

## 2027-01-02 follow-up — multi-distribution KVM qualification launched

**Branch:** `matrixflow-multi-os-kvm-qualification-v1` (branched from the successful Debian KVM baseline; no changes to `main`)  
**Workflow:** [MatrixFlow Multi-OS KVM Guest Qualification](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-multi-os-kvm.yml)  
**Scope:** three independent x86-64 Linux guest jobs, all using explicit QEMU hardware KVM acceleration.

### OS matrix

1. Debian 12 Bookworm — retain the already-qualified Debian baseline and retest through the common harness.
2. Ubuntu 24.04 LTS (Noble) — Canonical's official server cloud image.
3. Fedora Cloud 45 — Fedora Project's official Cloud Base qcow2 image; the workflow checks its SHA-256 against the published image digest.

Each job provisions cloud-init and SSH, records OS/kernel/compiler identity, runs matching CPU/memory/virtio-disk tests, compares the guest CPU test with its host runner and uploads an OS-specific report and serial console.

### New files

- `experiments/hypercloud/native_vmm/boot_linux_matrix.sh` — parameterized cloud-image/KVM boot, provisioning, benchmark and cleanup harness.
- `.github/workflows/matrixflow-multi-os-kvm.yml` — parallel Debian/Ubuntu/Fedora qualification matrix.
- `docs/hypercloud/MATRIXFLOW_MULTI_OS_KVM_QUALIFICATION.md` — test matrix, pass criteria, interpretation and runtime/OS boundary.

**Status at log entry:** implementation committed; execution results are pending. No distribution is marked passed until its individual GitHub Actions job completes and its artifacts are checked. This test validates Linux portability and guest compatibility; it does not yet install or benchmark the MatrixFlow runtime.


## 2027-01-02 follow-up — Debian, Ubuntu and Fedora KVM guests all passed

**Branch:** `matrixflow-multi-os-kvm-qualification-v1`  
**Workflow:** [run 53274465455](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455)  
**Result:** 3/3 OS jobs passed; each verified KVM, booted its official cloud image, completed cloud-init/SSH, ran CPU/memory/virtio filesystem tests and uploaded a report plus serial log.

| Guest | Guest CPU events/s | Host CPU events/s | Guest memory write | Random read | Random write |
|---|---:|---:|---:|---:|---:|
| Debian 12 | 2,488.04 | 2,536.41 | 30,221.45 MiB/s | 246.33 MiB/s | 164.22 MiB/s |
| Ubuntu 24.04.5 LTS | 2,473.58 | 2,551.01 | 29,497.46 MiB/s | 208.52 MiB/s | 139.01 MiB/s |
| Fedora Linux 45 Cloud | 3,029.52 | 3,329.48 | 59,310.46 MiB/s | 6.65 MiB/s | 4.43 MiB/s |

The Fedora runner was AMD EPYC 9V74; Debian and Ubuntu ran on Intel Xeon 6975P-C. Because these are separate shared hosts, this is an OS boot/compatibility pass, not a fair performance ranking. Fedora's much lower reported virtual-disk throughput should be investigated in repeated same-host tests before attributing it to Fedora.

Artifacts:
- [Debian report + serial log](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18456530788)
- [Ubuntu report + serial log](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18455833108)
- [Fedora report + serial log](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455/artifacts/18456171601)

### Next step: native MatrixFlow worker portability

Add a common CPU-only worker qualification that builds the existing MatrixFlow native runtime/worker in each guest, launches it as a process/service, runs the same deterministic task and validates identical outputs/checksums. Record OS/kernel/compiler and all runtime dependencies. This will establish whether MatrixFlow itself is portable across these Linux distributions, beyond the already-proven guest boot and standard sysbench tests.

Do not start a custom MatrixFlow kernel yet. Keep Linux responsible for device drivers, memory management, process scheduling and networking while MatrixFlow provides the higher-level worker, execution, resource discovery and routing layer. FreeBSD and Windows can follow after Linux worker portability is established.

**Not yet proven:** MatrixFlow runtime portability, guest-to-guest networking, persistent VM state, controller/worker recovery, or virtualization performance advantage. `main` remains untouched; no PR or merge created.


## 2027-01-02 follow-up — MatrixFlow runtime passed inside all three KVM guest OSes

**Branch:** `matrixflow-multi-os-kvm-qualification-v1`  
**Workflow:** [run 53274889966](https://github.com/pirateal/MatrixFlow/actions/runs/53274889966)  
**Result:** Debian 12, Ubuntu 24.04.5 LTS and Fedora Cloud 45 all passed the OS boot tests and the new in-guest MatrixFlow runtime qualification.

### What ran inside each guest

- Transferred the existing `experiments/hardware_pool/` worker runtime into the guest and ran 14 Python unit tests: 9 worker runtime tests plus 5 distributed compute tests. All passed.
- Executed all 53 deterministic campaign tasks covering FP4 vector operations, INT32 GEMM, Mandelbrot tiles, SHA-256, memory scan, prime sieve, sort, Monte Carlo and the 16 LUT2 truth-table functions. Each output matched its reference result.
- Compiled `experiments/cache_circuits/fp4_logic_fabric.c` inside the guest with GCC and strict warnings enabled (`-O2 -std=c11 -Wall -Wextra -Werror`).
- Passed all 16 LUT2 functions, 1,024 exhaustive four-bit ALU cases and the MF4-0 CPU test.
- Compared scalar-reference and 64-lane bit-sliced results at six input sizes. All six checksums matched in every guest, and the same checksums were observed across Debian, Ubuntu and Fedora.

| Guest | Python tests | Native C compile | Correctness/checksum |
|---|---:|---|---|
| Debian 12 | 14/14 | pass | pass |
| Ubuntu 24.04.5 | 14/14 | pass | pass |
| Fedora Cloud 45 | 14/14 | pass | pass |

Common checksum sequence (4 KiB through 4 MiB logical input): `849a6848dab6cfb1`, `6153e7a7b1dc5404`, `8b41890e4ebbf454`, `ea7459509914b950`, `1435eaa34c8406b5`, `e92963d144aa0a28`.

Both `MATRIXFLOW_GUEST_RUNTIME_QUALIFICATION_PASS` and `MATRIXFLOW_NATIVE_FP4_C_QUALIFICATION_PASS` were emitted by each OS job. The full evidence is in the workflow job logs; per-OS artifacts contain the sysbench report and serial log.

### Engineering decision

The current Linux worker-runtime approach now has an end-to-end compatibility pass inside three separate KVM guest distributions, including a native C FP4 fabric build. There is no reason to begin a bespoke kernel at this stage. Keep Linux responsible for kernel, drivers, memory, process and device management; MatrixFlow remains the higher-level execution fabric and resource/task control plane.

**Next step:** connect this already-tested worker runtime to the existing authenticated reverse-link/Mux transport inside the guest. Qualify worker registration, heartbeat, leased task dispatch, exact result return and reconnect using the existing transport—do not create a second network stack. Persistent disks, continuous guest services, cross-guest routing and controller failover remain unproven. `main` remains untouched; no PR or merge created.
