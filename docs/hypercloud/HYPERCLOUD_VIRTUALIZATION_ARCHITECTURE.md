# MatrixFlow HyperCloud Virtualization Architecture

**Track:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** design + host capability qualification  
**Deployment choice:** run virtualization inside existing HyperCloud Ubuntu workers  
**Base:** `matrixflow-hypercloud-distributed-ai-v1`

## Goals

Add VM capability to existing HyperCloud workers without replacing the current HardwarePool, authenticated transport, controller, distributed storage, or dashboard.

The first milestone is deliberately non-invasive: detect and report host virtualization capability. It must not install packages, load kernel modules, change sysctls, create bridges, open ports, or start guests automatically.

## Reality check: hosted-runner constraints

GitHub-hosted runners are themselves VMs. GitHub documents nested virtualization as technically possible but unsupported and experimental. A job cannot manufacture KVM access by installing QEMU: the underlying host must expose `/dev/kvm` and permit access to it.

Consequently:
- KVM is an optional per-worker capability, never assumed.
- x86-64 and ARM64 are probed independently.
- QEMU TCG software emulation is a fallback for small compatibility tests, not a performance substitute for KVM.
- A worker with neither usable KVM nor an installed QEMU system emulator remains a valid HyperCloud compute worker, but is not VM-capable.
- CI qualification records capability; it must not fail merely because GitHub does not expose nested virtualization.
- No claim of production VM hosting or persistent VM availability is made for ephemeral GitHub-hosted runners.

## Component architecture

```text
HyperCloud dashboard / operator
            |
            v
HyperCloud control plane (existing)
            |
            +---- HardwarePool worker registry + leases
            |
            +---- authenticated routed transport (existing)
            |
            v
Virtualization capability adapter (new, read-only first)
            |
            +---- host inventory: architecture, CPU flags, memory
            +---- KVM probe: /dev/kvm type + access
            +---- QEMU probe: architecture-specific system binaries
            +---- libvirt probe: client, daemon/socket availability
            |
            v
Host execution adapter (later, explicit opt-in)
            |
            +---- libvirt API (preferred lifecycle boundary)
            +---- QEMU/KVM (hardware acceleration when available)
            +---- QEMU TCG (software emulation when explicitly allowed)
            |
            v
Guest VM (isolated guest OS)
            |
            +---- bounded virtual CPU and RAM
            +---- per-VM disk image
            +---- isolated virtual network
            +---- cloud-init image provisioning
```

The HyperCloud controller remains the scheduler and source of truth. Each worker reports a versioned capability record. The scheduler places a VM only on a worker whose architecture, accelerator, memory, CPU, disk and network capabilities satisfy the VM request.

## Execution modes

| Mode | Qualification | Permitted use |
|---|---|---|
| `kvm` | Character device exists and current process can access it | Hardware-assisted same-architecture guests |
| `tcg` | Matching QEMU system emulator exists, KVM unavailable | Small, bounded software-emulation tests |
| `unavailable` | Neither usable KVM nor a usable QEMU emulator | No VM launch; ordinary HyperCloud tasks continue |

KVM support is architecture-specific. An x86-64 host accelerates x86 guests; ARM64 hosts accelerate ARM guests. Cross-architecture guests require emulation and are expected to be slower. VM live migration across x86-64 and ARM64 is out of scope.

## Integration boundaries

### HardwarePool

Do not create a second worker registry. Add a capability namespace such as:
- `virtualization.kvm`
- `virtualization.qemu_tcg`
- `virtualization.libvirt`
- `virtualization.arch.x86_64` or `virtualization.arch.aarch64`

Capabilities are evidence-based and refreshed on worker registration/heartbeat. Missing probe data means unknown, not supported.

### Scheduler

VM requests are separate from existing compute task payloads. Validate requests against strict limits before placement:
- allowed guest architecture and machine type;
- maximum vCPU and memory within host allocatable capacity;
- disk quota and storage backend;
- accelerator policy (`kvm_required`, `tcg_allowed`, or `kvm_preferred`);
- explicit runtime and image allowlists.

Do not let VM requests become arbitrary shell commands or arbitrary QEMU argument passthrough.

### Storage

Use the existing content-addressed DistributedStorageVolume for immutable guest base images and verified transfer. A running VM needs a writable per-instance disk with exclusive ownership/lease semantics. Do not place a live qcow2/raw disk on a generic blob store and assume it is safe for concurrent random writes. Start with local ephemeral disks on the worker; checkpoint/export a stopped VM disk as a closed artifact, hash it, and replicate it through the existing storage path. Persistent shared disks require a separately qualified block-storage design.

### Networking

Do not bridge guest interfaces directly onto the public runner network. First milestone has no guest networking. Later, use an isolated per-host user-mode/NAT network with egress restrictions, then integrate with the existing authenticated overlay only after guest identity, addressing, firewall rules and teardown are tested. No public listener or inbound port exposure by default.

### Dashboard

Expose host capability and guest lifecycle as distinct sections:
- host architecture and virtualization mode;
- KVM device visibility and access;
- QEMU/libvirt versions and availability;
- VM count, state, assigned resources and host;
- guest disk size and lifecycle timestamps.

Unknown/unavailable must be shown explicitly; never infer that a VM exists from a requested job.

## Security model

- Hypervisor management is privileged. Keep the libvirt control socket local to the worker and do not expose it directly over the network.
- The worker adapter accepts typed, schema-validated requests from the authenticated controller only.
- Use fixed image IDs and allowlisted machine profiles; reject raw command strings and arbitrary QEMU flags.
- Enforce per-VM CPU, memory, disk, process and lifetime limits.
- Do not mount the host filesystem, Docker socket, GitHub credentials, SSH keys or runner token into guests.
- Treat guest images and cloud-init user data as untrusted input.
- Use a dedicated unprivileged service identity and narrowly scoped libvirt permissions where supported.
- VM creation/destruction are audited control-plane actions. Require explicit operator authorization before enabling them.
- Default deny for guest network ingress; clean up TAP devices, processes and disks on teardown.
- Never store secrets in VM metadata, logs, artifacts or cloud-init templates.

## Phased implementation plan

### Phase 0 — Host qualification (this branch's first implementation)
1. Add a read-only capability probe with stable JSON output.
2. Detect architecture, CPU virtualization flags, `/dev/kvm` presence/type/access, QEMU system binaries, libvirt client/socket and memory.
3. Add unit tests for x86-64, ARM64, KVM, TCG-only and unavailable cases.
4. Run a non-blocking x86/ARM GitHub Actions matrix. Record actual hosted-runner results.
5. Do not install or start a hypervisor in the HyperCloud worker process.

**Exit criteria:** deterministic tests pass; CI artifacts show actual per-architecture capabilities; existing HyperCloud tests remain unaffected.

### Phase 1 — QEMU TCG smoke test — QUALIFIED
1. Install QEMU packages only inside a disposable workflow job.
2. Boot a bounded same-architecture Linux guest kernel plus BusyBox initramfs under TCG.
3. Verify guest boot/serial marker and guest-initiated clean poweroff.
4. Keep this as a test-only job; no persistent guest service.

**Qualification:** workflow run [53136108838](https://github.com/pirateal/MatrixFlow/actions/runs/53136108838) passed on both Ubuntu x86-64 and ARM64 runners. Guest boot markers and shutdown were verified. See [QEMU TCG qualification report](HYPERCLOUD_QEMU_TCG_QUALIFICATION.md).

**Scope limitation:** this proves a minimal kernel/initramfs guest, not a complete distro install or libvirt lifecycle. KVM acceleration remains unavailable on the qualified hosted runners.

### Phase 1b — Virtio disk persistence — QUALIFIED
1. Attach a 16 MiB raw virtual disk using the architecture-appropriate virtio block device.
2. Write a guest marker to a known disk sector and shut down QEMU.
3. Start a fresh QEMU process with the same disk image.
4. Read the marker from inside the guest and verify persistence.

**Qualification:** workflow run [53136395467](https://github.com/pirateal/MatrixFlow/actions/runs/53136395467) passed on x86-64 and ARM64. This proves local disk persistence across guest process restarts within one runner job. It is a raw-sector test, not yet a filesystem or runner-recycling persistence qualification. See [virtio disk qualification report](HYPERCLOUD_QEMU_DISK_QUALIFICATION.md).

### Phase 2 — Typed QEMU microVM profile — QUALIFIED
1. Add a typed profile with allowlisted architecture, vCPU, RAM, kernel, initramfs, disk, accelerator and lifetime fields.
2. Reject unknown fields, arbitrary QEMU flags, arbitrary shell commands, cross-architecture guests and guest networking.
3. Default to dry-run; require explicit `--execute` to launch.
4. Fail closed for KVM unless `/dev/kvm` is an accessible character device.
5. Run the profile against the two-pass virtio disk persistence test.

**Qualification:** unit workflow [53136883605](https://github.com/pirateal/MatrixFlow/actions/runs/53136883605) passed 12/12 tests on each architecture. End-to-end workflow [53136818546](https://github.com/pirateal/MatrixFlow/actions/runs/53136818546) passed on x86-64 and ARM64 using the typed profile to launch two QEMU guest processes and verify disk data after restart. See [typed microVM profile](HYPERCLOUD_MICROVM_PROFILE.md).

**Scope limitation:** this is a bounded worker-local execution primitive, not yet a controller-managed VM service or a full distribution install.

### Phase 2b — KVM acceleration qualification — BLOCKED BY HOSTED RUNNER CAPABILITIES
The initial probe found x86 `/dev/kvm` present but inaccessible, and ARM `/dev/kvm` absent. Do not attempt to bypass runner restrictions. Revisit only if an existing worker environment exposes accessible KVM.

### Phase 3a — Worker-local VM lifecycle manager — QUALIFIED
1. Wrap the typed profile in a worker-local manager with start/status/list/stop operations.
2. Store VM metadata in a `virtual_machines` table in SQLite; the existing HardwarePool database can be reused without creating a second worker registry.
3. Enforce vCPU, RAM, disk and wall-clock reservations; tag QEMU process identity and verify it before signaling.
4. Recover a running guest from a newly constructed manager instance using persisted PID and command-line identity.
5. Keep guest networking disabled and use local ephemeral disks on hosted runners.

**Qualification:** [run 53137691272](https://github.com/pirateal/MatrixFlow/actions/runs/53137691272) passed the actual QEMU start/guest-marker/manager-recreation/stop sequence on x86-64 and ARM64. The manager's unit tests also pass on both architectures. See [worker-local manager report](HYPERCLOUD_MICROVM_MANAGER.md).

### Phase 3b — Read-only VM dashboard inventory — QUALIFIED
The existing read-only status API and dashboard now expose sanitized VM registry metadata, including VM ID, state, architecture, vCPU, RAM and accelerator mode. Missing VM tables are reported as not configured.

**Qualification:** [run 53137970148](https://github.com/pirateal/MatrixFlow/actions/runs/53137970148) passed on x86-64 and ARM64.

### Phase 3c — Authenticated controller-to-worker VM command path — QUALIFIED
1. Extend the existing authenticated MuxTunnel/pool-control RPC with VM command claim, completion and failure operations.
2. Bind each command to the authenticated worker identity supplied by the Mux source; caller JSON cannot choose a worker identity.
3. Add durable SQLite VM commands with idempotent request IDs, architecture filtering, worker affinity, lease tokens and bounded retries on lease expiry.
4. Accept image IDs and bounded resources only; worker-side image resolution rejects path traversal, symlinks and arbitrary host paths.
5. Execute create/stop through the worker-local MicroVmManager and return lifecycle results through the existing control stream.

**Qualification:** [run 53138781197](https://github.com/pirateal/MatrixFlow/actions/runs/53138781197) passed queue, worker image-catalogue and authenticated RPC tests on x86-64 and ARM64. [run 53138891081](https://github.com/pirateal/MatrixFlow/actions/runs/53138891081) passed actual QEMU TCG guest boot, queued create, worker execution, manager recreation/recovery and queued stop on both architectures.

### Phase 3d — Controller VM inventory and authenticated dashboard controls — QUALIFIED
The controller records worker-confirmed VM instances in the shared HardwarePool SQLite database. The dashboard now shows VM inventory and command state, and offers typed create/stop controls. Write operations require a configured `MATRIXFLOW_VM_API_TOKEN` bearer token; without it, writes are disabled. Requests reject arbitrary fields and host paths.

**Qualification:** [run 53139502552](https://github.com/pirateal/MatrixFlow/actions/runs/53139502552) passed dashboard telemetry, bearer-token API tests and launch-control static checks on x86-64 and ARM64. [run 53139010451](https://github.com/pirateal/MatrixFlow/actions/runs/53139010451) passed controller inventory create/stop state tests.

### Phase 4 — Persistent image delivery and guest networking — NEXT
1. Build/import complete guest images and publish immutable image bundles through DistributedStorageVolume with SHA-256 verification.
2. Deliver image artifacts to the worker image catalogue before a create command can be claimed; retain a private writable disk per VM.
3. Add worker VM heartbeat/reconciliation so the controller detects stopped guests and worker loss rather than treating the last create result as permanently current.
4. Qualify disk export/checkpoint and restoration on a different persistent worker; do not assume generic blob storage is safe for live random writes.
5. Add per-host isolated guest networking and policy enforcement, then integrate with the existing routed overlay only after firewall, identity and teardown tests pass.
6. Add guest console/SSH access with explicit authentication and audit.

### Phase 4a — Worker VM heartbeat and loss reconciliation — IMPLEMENTED
1. VM-enabled workers periodically enumerate local QEMU process state and send a bounded, path-free VM inventory over the existing authenticated Mux control stream.
2. The controller derives worker identity from the authenticated stream and updates only VM records owned by that worker.
3. A controller-known VM missing from a worker's complete local inventory is marked `lost`; stale running VMs with no heartbeat for more than 90 seconds are exposed as `unreachable` in dashboard telemetry.
4. A subsequent heartbeat reconciles the VM back to its actual `running` or `stopped` state.

**Qualification passed:** [full run 53141203988](https://github.com/pirateal/MatrixFlow/actions/runs/53141203988) passed on Ubuntu x86-64 and ARM64. Each architecture passed 80 unit/integration tests, the authenticated heartbeat reconciliation tests, real QEMU guest boot/recovery/stop, and dashboard launch-control checks. The dashboard-specific workflow [53141203889](https://github.com/pirateal/MatrixFlow/actions/runs/53141203889) also passed.

### Phase 4b — Worker-local VM checkpoint command — IMPLEMENTED

1. Added a typed `checkpoint` command to the durable VM queue, pinned to the worker that owns the VM.
2. The dashboard/API only queues it when the controller records the VM as stopped and verifies that the owning worker is online and active.
3. The worker checks its actual local QEMU manager state, then exports the closed disk through `vm_disk_checkpoint.py` into its existing worker-local BlobStore.
4. The command result contains only a blob ID, whole-disk SHA-256, byte size, guest architecture and verification status; host paths are not sent to the controller.

**Qualification:** the full x86-64/ARM64 VM suite is being extended to include the queued checkpoint API and worker execution. The underlying stopped-disk export/restore utility already passed both architectures in [workflow 53141901683](https://github.com/pirateal/MatrixFlow/actions/runs/53141901683).

### Phase 4c — Automatic replicated VM checkpoint coordinator — IMPLEMENTED

`experiments/hypercloud/vm_checkpoint_replication.py` adds a controller-side replication coordinator over the existing authenticated `StorageClient` / Mux storage streams. The `pool_fabric` controller starts a background reconciliation loop that scans completed checkpoint commands, selects two online peers (preferring standby workers), validates the source checkpoint type, metadata, size and SHA-256, replicates immutable chunks, waits for each target's full verification acknowledgement, and stores an idempotent replication receipt in the controller SQLite database. If fewer than two peers are available, the loop defers and retries.

The coordinator is not a second storage engine. It calls the existing `replicate_blob` implementation and uses the existing worker storage nodes. The read-only VM API and dashboard now display completed replication receipts, replica worker identities, and each peer's observed online/role state.

**Qualification:** [full workflow 53144592699](https://github.com/pirateal/MatrixFlow/actions/runs/53144592699) passed 110 tests on each architecture, including controller selection/defer tests, actual authenticated StorageClient replication to two standby storage nodes, end-to-end verification of both replicas, and dashboard/API checkpoint inventory. Controller-scheduled restore/boot is not yet implemented. Replication across workers is verified, but it is not yet proof of persistence across runner recycling: the underlying workers/storage must remain available across that lifecycle.

### Phase 4d — Persistent VM recovery and guest networking — NEXT

1. Define replica retention/cleanup policy and expose replication retry/error detail in the dashboard.
2. Add a typed restore command that can run only on a worker holding a verified checkpoint replica and a matching architecture-specific kernel/initramfs image.
3. Restore the disk under a new VM identity, verify it, boot the guest, and update controller inventory only after the worker confirms guest startup.
4. Add failover policy with explicit operator controls, bounded retries and duplicate-boot prevention.
5. Qualify guest networking separately: isolated interfaces, authenticated guest identity, firewall policy, teardown and overlay routing before any inbound exposure.
6. Add guest console/SSH access with explicit authentication and audit.
### Phase 5 — HyperCloud VM qualification
1. Run multiple bounded VMs on eligible persistent workers.
2. Verify resource isolation, restart recovery, host-loss handling and disk integrity.
3. Measure VM boot latency, guest CPU throughput, memory overhead, disk I/O and network throughput.
4. Distinguish VM migration from restart-on-another-host; cross-architecture migration remains unsupported.
5. Qualify KVM on a host that actually exposes accessible `/dev/kvm`; retain TCG as a compatibility fallback, not a performance mode.
## Initial acceptance criteria

- Probe is read-only and requires only Python standard library.
- JSON schema includes probe version, host architecture, accelerator mode, KVM evidence, QEMU binaries, libvirt evidence and reasons.
- No KVM claim without accessible `/dev/kvm`.
- TCG is never reported as hardware acceleration.
- A failed VM capability probe does not mark the HyperCloud worker offline.
- Existing worker transport, task scheduling, storage and dashboard behavior remain unchanged.
- Main branch remains untouched; no merge without explicit approval.

## References

- GitHub-hosted runner limitations: https://docs.github.com/en/actions/concepts/runners/github-hosted-runners
- QEMU/libvirt KVM prerequisites: https://www.libvirt.org/drvqemu.html
- QEMU system emulation and accelerators: https://www.qemu.org/docs/master/system/introduction.html
- Ubuntu QEMU/KVM guide: https://ubuntu.com/server/docs/virtualization-qemu/
