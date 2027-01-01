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
