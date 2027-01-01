# HyperCloud cooperative execution lease prototype

**Date:** 2027-01-02  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** protocol primitives implemented; end-to-end Mux integration and watchdog-to-QEMU enforcement remain pending.

## Implemented components

### Controller: durable execution epochs

`VmCommandQueue` now persists one execution lease record per worker in `vm_worker_execution_leases`:

- monotonically increasing per-worker epoch;
- random lease identity;
- strictly increasing renewal sequence;
- active/revoked state;
- controller-side expiry timestamp.

Acquisition allocates epoch 1 for a new worker, and advances the epoch only after the prior lease is expired or revoked. A live unexpired lease cannot be silently replaced. Renewal requires the exact current epoch and lease identity, an active unexpired record, and increments the sequence in a SQLite immediate transaction. Revocation is bound to the exact active lease.

The controller database makes this durable across controller process restarts when the same database is retained. It is not a distributed consensus service and does not protect against database rollback, cloned controllers, or two independent databases.

### Worker: persistent anti-replay guard

`execution_lease.py` implements a worker-local SQLite record and monotonic-clock deadline:

- rejects a grant from a different authenticated worker identity;
- rejects stale epochs;
- rejects duplicate or out-of-order renewal sequences;
- rejects a changed lease identity within the same epoch;
- persists accepted epoch/sequence before activating the deadline;
- does not restore an active deadline after worker process restart;
- calls a supplied watchdog callback once when the local deadline expires or the current lease is revoked.

The caller must invoke `accept` only after the existing authenticated Mux control channel has authenticated the worker/controller session. The TTL is bounded to 3–90 seconds. The watchdog is a primitive; the current worker session has not yet wired it to QEMU process supervision.

## Tests added

- controller epoch allocation, unexpired lease exclusion, renewal sequence, controller-object restart, expiry/new epoch, stale renewal rejection and revoke;
- worker authenticated identity, TTL bounds, epoch monotonicity, replay/out-of-order rejection, persistent anti-replay state, no lease resurrection after worker restart, monotonic expiry callback and revoke binding.

The full x86-64 and ARM64 qualification workflow now compiles the new module and runs its tests. Record the exact run result in this document after both jobs finish.

## Safety boundaries

This is cooperative software authorization only. A worker that is partitioned from the controller may continue running an already-started guest until its local watchdog runs. A suspended host, compromised worker, broken supervisor, clock/runtime anomaly, or failed QEMU stop may defeat the cooperative mechanism. Therefore:

- no lost-worker automatic failover is authorized;
- no source-fenced state may be inferred from a lease expiry;
- no physical power-off or provider-side termination is claimed;
- the watchdog must be wired to a fail-closed QEMU process-group stop and tested before the prototype can be called operational;
- a separate Level 2 infrastructure fence remains mandatory for automatic failover.

## Next implementation steps

1. Integrate lease acquire/renew/revoke messages into the existing authenticated Mux control RPC, scoped to the authenticated worker identity.
2. Add a worker watchdog thread that stops all owned QEMU guests when authorization expires; report stop failures and keep the worker quarantined.
3. Gate new VM create/restore command execution on a currently valid execution lease.
4. Test disconnect, reconnect, delayed renewal, controller restart and watchdog stop behavior on both architectures.
5. Keep failover disabled pending an authoritative infrastructure fencing adapter.
