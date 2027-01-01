# HyperCloud recovery engineering roadmap

**Date:** 2027-01-02  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Policy:** isolated development branch; `main` remains untouched. CPU-first, x86-64 and ARM64 qualification. No automatic lost-worker failover until authoritative fencing is demonstrated.

This is the working checklist for HyperCloud recovery. Status changes only when implementation, focused tests, and the relevant qualification evidence are recorded.

## Recovery roadmap

| ID | Work item | Status | Evidence / exit condition |
|---|---|---|---|
| HC-R1 | Define restore evidence contract | **Complete** | Exact restore result schema; command-derived VM identity; source/blob identity; architecture; disk size/SHA-256; verified and guest-ready flags; network disabled. |
| HC-R2 | Worker-side read-only restore reconciliation | **Complete** | Inspects durable manager record, exact VM spec, allowlisted boot image, deterministic disk, complete authenticated checkpoint manifest, replica verification, local disk digest, current running state and guest serial marker. Restore absence remains ambiguous. |
| HC-R3 | Controller-side restore completion and uncertain restore resolution | **Complete** | Authenticated worker identity and pinned command; deterministic VM ID; source remains controller-recorded stopped; digest/size must match a completed checkpoint receipt; ordinary completion updates inventory. Close the same validation gap for normal leased restore completion before marking fully complete. |
| HC-R4 | Restore failure-injection coverage | **Complete for current reconciliation/completion contract** | Wrong digest/size, wrong VM identity, wrong source/blob, missing checkpoint receipt, missing manifest, corrupt local disk, missing guest marker, stopped guest, mismatched manager spec, and controller restart all remain fail-closed. |
| HC-R5 | Full x86-64 + ARM64 qualification | **Passed after hardening** | Full workflow passes both architecture jobs, including queue/worker, API, authenticated fabric, and real QEMU create/stop regressions. |
| HC-R6 | Recovery runbook and evidence record | **Runbook drafted; operator evidence record still to qualify** | `HYPERCLOUD_RECOVERY_RUNBOOK_20270102.md` documents incident capture, uncertain-command handling, source fencing, replica verification, stop conditions and non-goals. Still needs operator dry-run and evidence checklist validation. |
| HC-R7 | Authoritative worker fencing design | **Worker leases, independent host supervisor and provider-neutral fence receipt contract qualified on x86-64 + ARM64; real infrastructure adapter still required** | Select a fencing authority and prove stale/partitioned workers cannot resume or continue guest execution after lease/authority loss. Heartbeats alone do not qualify. |
| HC-R8 | Operator-controlled lost-worker failover | **Blocked on HC-R7** | Only after fencing, checkpoint freshness, replica selection, controller restart, and split-brain fault-injection tests pass. No automatic failover before then. |

## Safety invariants

1. An expired VM command lease is quarantined as `uncertain`; it is never blindly replayed.
2. A restore command is never requeued from an absence report. Missing manager metadata does not prove no disk or QEMU side effect occurred.
3. A restore is accepted only when worker-local evidence matches the deterministic command identity and the controller's completed checkpoint record.
4. The source VM must remain controller-recorded stopped. This is not proof of physical fencing.
5. Guest networking remains disabled in this qualification path.
6. Worker evidence is authenticated transport evidence, not cryptographic hardware attestation.
7. No claim of automatic failover, exactly-once execution, or durable availability across ephemeral GitHub runner recycling is made.

## Current execution order

- [x] Implement worker-side restore inspection and controller reconciliation.
- [x] Harden the ordinary (non-reconciliation) restore completion path to enforce checkpoint digest, size, deterministic identity, and a stopped source on a different worker.
- [x] Add controller tests for ordinary restore completion with valid checkpoint evidence, wrong digest, and wrong command-derived VM identity; add worker tests for mismatched VM specs and symlinked restored disks.
- [x] Expand remaining adversarial restore result and worker-state tests for digest, size, command-derived identity, manager spec and disk symlink.
- [x] Full x86-64 and ARM64 qualification after hardening: [run #53153264519](https://github.com/pirateal/MatrixFlow/actions/runs/53153264519); remote VM-control qualification: [run #53153264218](https://github.com/pirateal/MatrixFlow/actions/runs/53153264218). Both architecture jobs passed.
- [x] Update this checklist and the replica-restore milestone document with exact commit/run evidence.
- [x] Record the fencing threat model, authority levels, receipt contract, state machine and validation plan in HYPERCLOUD_FENCING_DESIGN_20270102.md.
- [x] Implement durable controller-side per-worker execution epochs, lease identities, renewal sequences and revoke state.
- [x] Implement worker-side persistent anti-replay guard, bounded TTL, monotonic deadline, restart-safe sequence persistence and watchdog callback primitive.
- [x] Integrate lease acquire/renew/revoke RPC with authenticated Mux source identity.
- [x] Gate VM command claims on a valid execution lease and recheck authorization after guest launch.
- [x] Wire watchdog expiry/revocation to manager-controlled QEMU process-group shutdown; surface unconfirmed stops.
- [x] Test stop-all against a real managed QEMU process group on both architectures; test Mux lease RPC, watchdog expiry/revoke, controller restart, replay rejection and superseded-session handling: [full run #53155591701](https://github.com/pirateal/MatrixFlow/actions/runs/53155591701); [remote control run #53155591549](https://github.com/pirateal/MatrixFlow/actions/runs/53155591549).
- [x] Implement an independent host supervisor using persisted CLOCK_BOOTTIME deadline + kernel boot ID, with a systemd unit template.
- [x] Verify a separate supervisor process stops a real managed QEMU process group after the worker lease expires: [full run #53156911450](https://github.com/pirateal/MatrixFlow/actions/runs/53156911450).
- [x] Initial host supervisor expiry/revocation/boot-generation tests and real managed QEMU stop path passed on x86-64 + ARM64: [run #53156076315](https://github.com/pirateal/MatrixFlow/actions/runs/53156076315).
- [x] Complete follow-up x86-64 + ARM64 qualification including legacy worker-lease DB migration: [run #53156251229](https://github.com/pirateal/MatrixFlow/actions/runs/53156251229).
- [x] Implement provider-neutral fence receipt validation and durable request/uncertain/fenced journal; no adapter or failover action is wired.
- [x] Qualify fence receipt contract on x86-64 and ARM64: [run #53156911450](https://github.com/pirateal/MatrixFlow/actions/runs/53156911450).
- [ ] Select and test a real Level 2 infrastructure adapter; do not enable failover. Target platform and independent credentials/trust root are not yet specified.
- [x] Draft a fail-closed operator recovery runbook; perform a dry-run against synthetic incident evidence before marking it operational: `docs/hypercloud/HYPERCLOUD_RECOVERY_RUNBOOK_20270102.md`.
- [ ] Fault-inject reconnect, delayed/replayed renewals, controller restart and worker watchdog behavior on x86-64 and ARM64; specifically test that an expired lease cannot be revived by a delayed renewal in the same epoch.
