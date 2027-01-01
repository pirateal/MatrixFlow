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

## Deliberate boundary

This is a worker-local restore-and-start primitive, not yet automatic failover. The controller does not yet select a replica holder, fence the old worker, enqueue a restore lease, or atomically replace the old VM inventory record. Those are the next integration tasks. Do not claim automatic failover until the controller workflow proves that sequence under a simulated worker loss and controller restart.

## Next steps

1. Add a typed `restore` command to the existing durable VM command queue, pinned to a verified replica-holder worker.
2. Have the worker command adapter call this primitive using the authenticated storage client already attached to its session.
3. Validate the restore result and update VM inventory only after the guest has emitted its boot marker.
4. Add source-worker fencing / lease expiry so two copies of one logical VM cannot run concurrently.
5. Add controller-restart and replica-holder-loss tests, then run the full x86-64 and ARM64 workflow.
6. Only after those pass, expose operator-controlled failover in the dashboard.

## Operational reality

GitHub-hosted runners are ephemeral. Two replica acknowledgements prove separate worker-local copies at qualification time; they do not prove that data survives all hosted runners recycling. Durable VM service availability still needs storage on independently persistent machines or an external durable storage backend.
