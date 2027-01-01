# HyperCloud cooperative execution lease prototype

**Date:** 2027-01-02  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** integrated into the authenticated Mux worker control loop; full qualification pending.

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

The caller must invoke `accept` only after the existing authenticated Mux control channel has authenticated the worker/controller session. The TTL is bounded to 3–90 seconds. The worker session first stops any manager-recorded guests left by a prior session (and refuses to acquire a new lease if a stop cannot be confirmed). It then acquires a lease after authenticated Mux registration. Lease renewals use a dedicated second authenticated Mux control stream and a background thread every two seconds, so a long VM startup does not starve lease renewal. VM command claims are gated on a locally valid lease. A background watchdog checks the durable lease identity/revocation state and the monotonic deadline. On expiry or revocation it invokes the worker executor's stop-all routine; every running manager-recorded guest is stopped and the result (including failures) is logged. The worker rechecks authorization after a VM command returns to close the race where a lease expires during guest launch. A superseded guard will not stop guests owned by a newer accepted epoch, while an explicit revoke of its own epoch is acted on promptly. Graceful session shutdown attempts an authenticated revoke; if the control channel is lost, the watchdog remains alive in the worker process until the local TTL expires.

This is still cooperative process supervision: if the worker agent itself is killed while QEMU survives as a separate process group, the in-process watchdog cannot run. A host-level service supervisor or infrastructure fence is still needed for stronger guarantees.

## Authenticated Mux integration

The existing pool control RPC now supports worker-scoped acquire, renew and revoke operations. The worker identity comes from the authenticated Mux source; caller-supplied worker IDs are ignored. A worker with VM execution enabled must hold a current lease before it can claim a VM command. Reconciliation remains read-only and can run without a lease.

## Tests added

- controller epoch allocation, unexpired lease exclusion, renewal sequence, controller-object restart, expiry/new epoch, stale renewal rejection and revoke;
- authenticated Mux lease acquire/renew/revoke RPC bound to the authenticated source identity;
- worker watchdog thread, superseded-epoch protection, and guest stop-all success/failure reporting;
- worker authenticated identity, TTL bounds, epoch monotonicity, replay/out-of-order rejection, persistent anti-replay state, no lease resurrection after worker restart, monotonic expiry callback and revoke binding.

**Qualification passed:** full HyperCloud run [#53155591701](https://github.com/pirateal/MatrixFlow/actions/runs/53155591701) passed on x86-64 and ARM64. Both jobs compiled the integrated Mux/lease path, ran the controller and worker lease suites, verified the real managed QEMU process-group stop path, passed dashboard/API and authenticated fabric regressions, and completed the real guest create/stop smoke test. Dedicated remote VM-control run [#53155591549](https://github.com/pirateal/MatrixFlow/actions/runs/53155591549) also passed on both architectures and exercised authenticated lease RPC.

The first real-QEMU stop test attempt exposed a malformed fake-QEMU fixture (literal escaped newlines); the fixture was corrected, and the final qualification above passed.

## Safety boundaries

This is cooperative software authorization only. A worker that is partitioned from the controller may continue running an already-started guest until its local watchdog runs. A suspended host, compromised worker, broken supervisor, clock/runtime anomaly, or failed QEMU stop may defeat the cooperative mechanism. Therefore:

- no lost-worker automatic failover is authorized;
- no source-fenced state may be inferred from a lease expiry;
- no physical power-off or provider-side termination is claimed;
- the watchdog must be wired to a fail-closed QEMU process-group stop and tested before the prototype can be called operational;
- a separate Level 2 infrastructure fence remains mandatory for automatic failover.

## Next implementation steps

1. [x] Integrate lease acquire/renew/revoke messages into authenticated Mux control RPC, scoped to the authenticated worker identity.
2. [x] Add worker watchdog and QEMU stop-all callback; surface stop failures.
3. [x] Gate VM command claims and recheck lease after guest launch.
4. [x] Test stop-all against a real managed QEMU process group on both architectures; test authenticated Mux lease RPC, watchdog expiry/revoke, controller restart, stale epoch/replay rejection and superseded-session handling. [Full run #53155591701](https://github.com/pirateal/MatrixFlow/actions/runs/53155591701).
5. [ ] Keep failover disabled pending an authoritative infrastructure fencing adapter.

## Independent host supervisor prototype

A separate `lease_supervisor.py` process now reads the worker lease record and can stop manager-recorded QEMU guests without the worker agent process being alive. It is designed to run under the included systemd unit:

- `experiments/hypercloud/lease_supervisor.py`
- `experiments/hypercloud/systemd/matrixflow-hypercloud-lease-supervisor.service`

The worker persists both a lease deadline in Linux `CLOCK_BOOTTIME` and the kernel boot ID. `CLOCK_BOOTTIME` advances across system suspend, unlike ordinary monotonic time on Linux. The supervisor treats missing, malformed, revoked, expired, unreadable, or prior-boot lease records as unauthorized and attempts to stop every running VM recorded by the manager. A stop is only counted as complete when the manager confirms the guest stopped; failures remain visible in the supervisor result.

### Example host configuration

Create `/etc/matrixflow/hypercloud-worker.env` with values matching the worker installation and use the same OS account for the worker and supervisor:

```ini
MATRIXFLOW_WORKER_ID=pool-worker-1
MATRIXFLOW_EXECUTION_LEASE_DB=/var/lib/matrixflow/matrixflow-vms.sqlite3.execution-lease.sqlite3
MATRIXFLOW_VM_DB=/var/lib/matrixflow/matrixflow-vms.sqlite3
MATRIXFLOW_VM_LOG_ROOT=/var/log/matrixflow/hypercloud-vms
```

The included unit currently assumes the repository is installed at `/opt/matrixflow` and the service account is `matrixflow`. Adjust those paths/account to the actual host before installation. Then install the unit under `/etc/systemd/system/`, reload systemd, enable it, and verify `systemctl status matrixflow-hypercloud-lease-supervisor` and its journal. Do not enable worker VM execution on a host until the supervisor is active and its paths/permissions have been verified.

**Initial qualification passed:** host supervisor implementation and six unit tests passed in both architecture jobs of full run [#53156076315](https://github.com/pirateal/MatrixFlow/actions/runs/53156076315). A follow-up added explicit migration coverage for pre-existing worker lease databases and passed full x86-64/ARM64 qualification in [#53156251229](https://github.com/pirateal/MatrixFlow/actions/runs/53156251229). Both architecture jobs succeeded.

This supervisor is stronger than an in-process thread because it survives worker-agent termination, but it is still a cooperative software service. If the supervisor itself is killed, the host is compromised, or QEMU is outside the manager's recorded process inventory, it cannot guarantee guest termination. It is not a Level 2 infrastructure fence and does not authorize automatic failover.
