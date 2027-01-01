# HyperCloud replica restore — implementation milestone

**Date:** 2027-01-02  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** worker-local restore primitive implemented; full x86-64 and ARM64 qualification passed  
**Scope:** no changes to `main`; no public guest networking or inbound listeners.

## What changed

Added `experiments/hypercloud/vm_replica_restore.py` and its focused test suite.

The restore primitive accepts a StorageClient supplied by the existing authenticated MatrixFlow Mux storage path. It does not create a new network or worker registry. Before creating a VM it:

1. Validates source and destination VM IDs, blob ID, image ID, resource bounds and accelerator policy.
2. Requires the checkpoint to be complete and tagged as a HyperCloud VM disk checkpoint.
3. Checks source VM identity, guest architecture, size and SHA-256 metadata.
4. Calls the remote storage node's end-to-end verify operation.
5. Requires the destination worker architecture to match the guest architecture.
6. Resolves kernel and initramfs only from an installed image directory; rejects symlinks and path escapes.
7. Downloads into a unique temporary file, checks the returned receipt and independently recomputes the full disk SHA-256.
8. Atomically links the verified disk into the worker's private VM state directory without overwriting an existing disk.
9. Starts a new VM identity with guest networking disabled.
10. Removes the newly restored disk if QEMU launch fails.

The source checkpoint and replica remain immutable. The operation is safe to retry with a new destination VM identity; an existing destination disk is never overwritten.

## Tests added

The focused suite covers:
- successful remote replica download, digest verification and VM start;
- architecture mismatch rejection before disk download;
- source VM identity mismatch;
- missing allowlisted guest image;
- no-overwrite behavior;
- cleanup after synthetic QEMU launch failure;
- tampered source metadata rejection.

The full x86-64/ARM64 qualification workflow compiled the module and ran the focused tests on both architectures. All seven focused restore tests passed on each architecture (14/14 total). The complete workflow passed on both jobs, including existing HardwarePool/authenticated-fabric regressions, real QEMU guest create/stop, dashboard launch-control checks, and evidence upload.\n\n**Qualification:** GitHub Actions run [#53146086799](https://github.com/pirateal/MatrixFlow/actions/runs/53146086799), commit `f8838d4351aba55ad7625be6160ee69eb89e8200`. Both `Full VM qualification / x86_64` and `Full VM qualification / aarch64` concluded successfully. The real guest boot in this workflow validates the existing queued create/stop path; it does not yet exercise restore of a replicated disk through the controller.

## Durable restore-command integration

The integration now adds a typed `restore` operation to the existing SQLite VM command queue and worker executor, plus an authenticated dashboard API endpoint.

- `enqueue_restore` pins the command to a different destination worker and guest architecture.
- Queue admission currently requires the source VM to be controller-recorded as **stopped**. A VM merely missing from a heartbeat is not considered safely fenced.
- The worker receives a `StorageClient` backed by its own local `StorageNode` and BlobStore. The checkpoint was already replicated to that worker over the existing authenticated Mux fabric; restore reads the local replica through the bounded storage protocol over an in-process socketpair. No new network listener or second transport is created.
- The worker downloads and independently verifies the checkpoint, starts a new VM identity with guest networking disabled, and returns the checkpoint digest and source identity.
- The worker waits for `MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING` in the guest serial log. A guest that exits or fails to emit the marker is stopped and its destination disk is removed.
- The worker returns `guest_boot_verified: true`; the controller requires this explicit proof in the exact result schema before inserting the destination VM into inventory. The source inventory record remains stopped.
- `POST /api/vms/restore` requires a stopped source VM, an online active destination worker with matching architecture, and a completed replication receipt whose checkpoint command belongs to that exact source VM and whose replica list includes the target worker.

**Qualification passed:** latest full workflow [#53147673194](https://github.com/pirateal/MatrixFlow/actions/runs/53147673194) completed successfully on x86-64 and ARM64 after local-replica wiring and guest boot-marker enforcement. Both jobs passed compilation, queue/worker tests, dashboard API tests, existing HardwarePool/authenticated-fabric regression tests, and real QEMU guest create/stop. The focused restore queue, worker, API and missing-boot-marker tests passed on both architectures. The preceding dashboard/API workflow [#53146982789](https://github.com/pirateal/MatrixFlow/actions/runs/53146982789) also passed on x86-64 and ARM64.

This provides a controlled stopped-VM replica restore path. It is intentionally **not** lost-worker automatic failover: a stopped inventory state is not proof that a partitioned or unreachable host cannot still execute a guest. Strong failover still needs an authoritative worker/session fencing mechanism and recovery tests proving that the old guest cannot continue running.

## VM command lease expiry — side-effect quarantine

A further controller-recovery hazard was identified: VM command leases use the HardwarePool lease interval, while QEMU launch, disk checkpointing and replica restore can take substantially longer. If a controller reclaims an expired VM command blindly, a side effect may already have happened on the worker. Replaying a create or restore can therefore duplicate guest execution or race disk state.

The VM command queue now marks an expired leased command `uncertain` and clears its lease instead of automatically returning it to `queued`. The record explicitly says the side-effect outcome is unknown and reconciliation is required. A regression test forces a create lease to expire and confirms that repeated claims do not replay it.

This is deliberately **at-most-once admission with quarantine**, not automatic exactly-once execution. It trades availability for safety until a worker inventory reconciliation can prove whether the deterministic command-derived VM identity exists and whether its guest/disk state is valid. An uncertain command must not be manually requeued merely because its worker stopped heartbeating.

**Qualification passed:** [#53148841054](https://github.com/pirateal/MatrixFlow/actions/runs/53148841054) completed successfully on both x86-64 and ARM64, including the new expired-lease quarantine regression test, all existing HardwarePool/authenticated-fabric tests, and real QEMU guest create/stop.

## Restore admission hardening — live source requirement

After the initial restore integration, the API admission gate was tightened further. A restore request now also requires the original worker to be online and the source VM's last worker-state heartbeat to be recent (at most 90 seconds old). This rejects the straightforward lost-worker case even if the controller's VM inventory still says `stopped`. A regression test marks the source worker offline after its stop acknowledgement and confirms that restore is refused.

**Qualification:** full x86-64 and ARM64 workflow [#53148505593](https://github.com/pirateal/MatrixFlow/actions/runs/53148505593) passed both jobs with this gate and regression test.

This is a fail-closed admission check, **not an authoritative hardware fence**. It does not prove that an independently partitioned host has lost power or cannot resume a guest after a network partition. The live source requirement is intentionally conservative and can prevent restore when a worker is genuinely lost. A proper future failover path still needs an enforceable host/session fencing authority and proof that a stale worker cannot execute the old VM after its authority expires.

## Deliberate boundary

This is a worker-local restore-and-start primitive, not yet automatic failover. The controller does not yet select a replica holder, fence the old worker, enqueue a restore lease, or atomically replace the old VM inventory record. Those are the next integration tasks. Do not claim automatic failover until the controller workflow proves that sequence under a simulated worker loss and controller restart.

## Next steps

1. Add an authoritative source-worker/session fence; do not infer fencing from missed heartbeats.
2. Add controller-restart / replica-holder-loss tests and idempotent restore reconciliation.
3. Only after those pass, expose operator-controlled lost-worker failover in the dashboard.

## Operational reality

GitHub-hosted runners are ephemeral. Two replica acknowledgements prove separate worker-local copies at qualification time; they do not prove that data survives all hosted runners recycling. Durable VM service availability still needs storage on independently persistent machines or an external durable storage backend.


## Worker-side command reconciliation — evidence-first inspection

The worker executor now exposes a read-only `reconcile(command)` inspection path for uncertain VM commands. It does not execute, stop, restart, overwrite, or otherwise mutate a VM.

For a deterministic **create** command identity, the worker derives the expected VM ID and checks the durable QEMU manager record, exact VM specification fields, deterministic disk path and file, serial log, guest-ready marker, and current running process state. It reports one of three outcomes:

- `completed`: all required local evidence agrees and the guest is currently running;
- `not_executed`: both the VM metadata record and deterministic disk are absent;
- `ambiguous`: evidence is incomplete or contradictory, including a partial disk without a manager record, missing serial proof, or a guest that is no longer running.

A stopped guest after a previously observed boot is deliberately ambiguous: the worker cannot infer whether the command completed and the guest subsequently exited, or whether another lifecycle action intervened. The controller must not replay it automatically.

**Restore remains quarantined.** Its reconciliation requires reopening the authenticated replica manifest, verifying the expected checkpoint digest against the restored disk, and checking the guest boot evidence. Until that full proof path is implemented, the worker returns `ambiguous` for restore commands. Checkpoint commands likewise remain ambiguous pending storage-manifest verification.

The current change adds the worker-local inspection primitive and focused unit tests. It does not yet resolve the durable controller queue's `uncertain` rows or expose a new network RPC. That integration is the next step; no caller-supplied boolean or unauthenticated assertion is accepted as proof.

The evidence is local process/disk/serial evidence, not a physical host fence. It does not authorize lost-worker failover or prove a partitioned host cannot resume.


## Authenticated controller reconciliation path

The evidence-first create reconciliation primitive is now connected to the existing authenticated HardwarePool control stream. Workers can request a bounded list of uncertain commands pinned to their own worker identity, inspect local state, and return evidence through the same MuxTunnel control session. The controller derives the worker identity from the authenticated stream; the RPC does not accept a caller-supplied worker ID.

Controller resolution currently supports **create**:
- A completed result must name the deterministic VM ID derived from the command ID and pass the normal create-result validation before the command is marked completed and the VM inventory is updated.
- A worker-proven not-executed result can return a create command to the queue, still pinned to the same worker.
- Ambiguous evidence leaves the command quarantined.
- Repeated ambiguous inspections are rate-limited by a 30-second cooldown to avoid event/log churn.
- Polling is bounded to eight uncertain commands per RPC by default and only returns commands owned by the authenticated worker.

Stop, checkpoint and restore remain quarantined when uncertain. Restore additionally needs checkpoint manifest and disk digest verification; stop needs a stronger lifecycle proof; checkpoint needs storage-manifest verification. This integration is not a cryptographic attestation of worker state and does not establish physical fencing against a partitioned or compromised host. It is a trusted-worker recovery mechanism over the already authenticated session, not permission for lost-worker failover.

Qualification run #53149241360 / #53149241432 passed the preceding worker-local evidence collector on both x86-64 and ARM64, including real QEMU guest create/stop. The controller RPC integration is under a new full x86-64 + ARM64 qualification run; do not treat that run as passed until both jobs complete successfully.


## Replica degradation and controller-restart qualification

**Qualification passed:** full x86-64 and ARM64 run [#53151369663](https://github.com/pirateal/MatrixFlow/actions/runs/53151369663), commit `368a2520ff903e231c17b25d3eabe3567c3c4779`.

The new multi-replica fault-injection test creates and verifies two independent replicas, makes the source storage stream unavailable, corrupts a chunk in replica A, confirms replica A fails verification, and restores the VM disk from replica B. The restored disk is independently checked against the original SHA-256 and byte content; the guest-ready marker is required and guest networking remains disabled. This uses a simulated source outage and a test boot manager; it validates replica selection/recovery logic, not a physical worker failure or real QEMU restore boot.

The durable command queue test expires a VM create lease, reopens the same SQLite database through fresh controller objects, and verifies the command remains `uncertain` and cannot be claimed again. Both architecture jobs also passed the full existing HardwarePool/authenticated-fabric regressions, dashboard checks, and real QEMU queued create/stop path.

A further targeted test now exercises an **uncertain restore** lease across controller restart and confirms the current controller deliberately refuses to resolve it from unqualified evidence. That additional test is in the next full qualification run [#53151536145](https://github.com/pirateal/MatrixFlow/actions/runs/53151536145); it is pending and is not included in the pass claim above.

These results establish recovery from one unavailable source plus one corrupt replica when another verified copy is reachable. They do not establish automatic failover, source-worker fencing, or durable availability after all ephemeral GitHub-hosted runners recycle.


## Uncertain restore quarantine — controller restart qualification

**Qualification passed:** full x86-64 and ARM64 run [#53151536145](https://github.com/pirateal/MatrixFlow/actions/runs/53151536145).

The new regression test creates and stops a source VM in the durable controller inventory, leases a restore command to a different worker, expires that lease, and reopens the same SQLite database through fresh controller instances. The restore remains `uncertain`, is not claimable, and cannot be resolved as completed using an empty/unqualified result. A second controller reopen confirms the quarantine persists.

Both architecture jobs passed the complete VM qualification sequence: compilation, typed VM lifecycle, durable queue and worker adapter tests, dashboard telemetry and bearer API tests, HardwarePool/authenticated-fabric regressions, real QEMU guest create/stop, dashboard launch controls, and evidence upload.

This is an intentional safety boundary, not a restore-recovery implementation. Restore reconciliation still requires a worker-side proof that binds the deterministic VM identity and exact manager specification to the restored disk, independently verifies the checkpoint manifest and disk digest, and confirms current guest-ready state. Until that proof is implemented and validated by the controller, uncertain restore commands remain quarantined. No automatic failover or authoritative source-worker fencing is claimed.


## Evidence-based restore reconciliation — implementation and qualification

**Implementation branch:** `matrixflow-hypercloud-virtualization-v1`  
**Full qualification passed:** [run #53152433574](https://github.com/pirateal/MatrixFlow/actions/runs/53152433574), both x86-64 and ARM64.

The worker's read-only restore reconciliation now inspects the deterministic VM ID derived from the original command. It refuses to infer non-execution from an absent manager record; restore absence remains ambiguous because disk or temporary-file side effects may exist.

For a completed restore, the worker now requires all of the following evidence to agree:

1. The command payload has the exact restore schema and command-derived VM identity.
2. The durable manager record names that VM and its exact requested architecture, vCPU, memory, acceleration, timeout, and network-disabled configuration.
3. The recorded disk path is exactly the deterministic destination disk.
4. Kernel and initramfs paths still resolve to the installed, allowlisted image for the command.
5. The authenticated storage client can reopen the complete HyperCloud checkpoint manifest; checkpoint kind, source VM, architecture, size and SHA-256 metadata must be valid.
6. The replica's storage verification agrees with the manifest, and the restored disk's size and independently computed SHA-256 agree with the checkpoint.
7. The manager reports the VM currently running and the serial log contains the guest-ready marker.

Only then does the worker return the existing strict restore-result schema. Missing storage access, missing manager records, mismatched specs, corrupt disks, missing serial proof, or stopped guests return ambiguous evidence. Restore reconciliation never returns `not_executed`.

The controller now accepts completed restore reconciliation only for the authenticated command's pinned worker and deterministic VM ID. It checks the exact evidence schema, source/blob identity, architecture, disabled guest networking, verified/boot flags, digest syntax, and disk-size bounds. It also finds the controller-recorded completed checkpoint command for that source VM and blob and requires the reported digest and size to match that checkpoint receipt. The source VM must still be controller-recorded stopped. The controller then uses the ordinary completion path to atomically add the restored VM to inventory.

A restore cannot be requeued based on an absence claim. The new regression test explicitly verifies that `not_executed` evidence is rejected and the restore remains quarantined. Additional tests cover a valid restored disk, local disk corruption, unavailable verification, checkpoint digest mismatch, deterministic VM identity, and controller restart quarantine.

**Qualification:** run [#53152433574](https://github.com/pirateal/MatrixFlow/actions/runs/53152433574) passed both architecture jobs. The full workflow includes the durable command queue and worker adapter suites, dashboard/API tests, HardwarePool/authenticated-fabric regressions, real QEMU guest create/stop, dashboard launch checks, and evidence upload.

### Current boundary

This is authenticated worker evidence, not cryptographic hardware attestation. It proves consistency among the controller's checkpoint record and the worker's reported local manager, disk, storage and serial state; it does not prove a malicious or compromised worker is truthful. It does not establish authoritative source-worker fencing, protect against a partitioned old host resuming execution, or enable automatic lost-worker failover. The source-worker live/recent-heartbeat admission gate remains in place, and uncertain restore commands without complete proof remain quarantined.


## Normal restore completion hardening — qualification passed

The ordinary leased restore completion path now applies the same core integrity binding as uncertain-restore reconciliation. A successful restore result must:

- use the VM ID deterministically derived from the command ID;
- match the source VM, checkpoint blob and guest architecture in the queued command;
- report verified checkpoint data, guest-ready serial proof, a running guest, and guest networking disabled;
- match the SHA-256 and byte size from a controller-recorded completed checkpoint command for the exact source VM and blob; and
- retain a source VM recorded stopped on a different worker.

This closes a gap where an authenticated worker's ordinary restore completion could previously pass schema checks without the controller comparing the reported digest and size to its checkpoint receipt.

Additional tests cover a valid ordinary restore completion, rejection of a digest not in the checkpoint receipt, rejection of a non-deterministic VM ID, rejection of a disk-size mismatch, mismatched worker-side VM specs, and a symlink presented as the restored disk.

**Qualification passed:** full x86-64 and ARM64 run [#53153264519](https://github.com/pirateal/MatrixFlow/actions/runs/53153264519), commit `65464cae6a48db83637fbd7360388eb861d22503`. Both architecture jobs completed the complete virtualization qualification, including the durable command queue and worker adapter suites, dashboard/API, authenticated fabric regressions, real QEMU guest create/stop, and evidence upload. The dedicated remote VM-control workflow [#53153264218](https://github.com/pirateal/MatrixFlow/actions/runs/53153264218) also passed on x86-64 and ARM64.

The tracked checklist is [HYPERCLOUD_RECOVERY_ROADMAP_20270102.md](HYPERCLOUD_RECOVERY_ROADMAP_20270102.md).
