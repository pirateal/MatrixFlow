# HyperCloud source-worker fencing — design decision record

**Date:** 2027-01-02  
**Branch:** matrixflow-hypercloud-virtualization-v1  
**Status:** design only; no lost-worker failover enabled  
**Related:** HYPERCLOUD_RECOVERY_ROADMAP_20270102.md

## Decision

HyperCloud must not restore a VM onto another worker merely because the source worker heartbeat is stale, a Mux session disconnected, a lease expired, or a worker stopped responding. Those observations describe controller reachability, not whether the old QEMU process can still execute.

The next failover design must require a fence receipt from an authority that can prevent the old execution environment from running again. Worker-reported status is not sufficient.

## Threat model

The safety property is:

> For a VM identity and checkpoint generation, at most one worker may be authorized to execute the guest at a time. A destination restore is not admitted until the prior execution authority has been revoked and the source execution environment is proven unable to resume.

Failure cases to handle:

- network partition between controller and source worker while source QEMU continues running;
- controller restart during fence or restore;
- worker process pause, host suspend/resume, or delayed message delivery;
- stale worker reconnecting with an old authenticated session;
- replayed or reordered lease renewals and fence receipts;
- worker clock skew or wall-clock jumps;
- provider API timeout where the fence action may have happened but the result is unknown;
- controller database rollback, loss, or split-brain;
- compromised worker returning fabricated local inventory.

A heartbeat timeout, TCP close, TLS/Mux session replacement, local PID disappearance, or worker-signed assertion cannot by itself satisfy the safety property.

## Fencing strength levels

### Level 0 — reachability observation (not a fence)

Examples: missed heartbeat, closed tunnel, stale worker inventory, expired command lease. These can trigger investigation and quarantine only. They must never authorize restore.

### Level 1 — cooperative worker lease (defense in depth)

A trusted worker supervisor receives a monotonically increasing execution epoch and a short-lived signed lease. QEMU launch requires a valid lease; the supervisor renews it and kills the guest process group when renewal expires. Reconnects with an older epoch are rejected.

This reduces risk for cooperative, correctly functioning hosts. It is not authoritative against a compromised, suspended, or broken host, and it cannot alone authorize lost-worker failover. It is a useful additional guard, not the final fence.

### Level 2 — authoritative infrastructure fence (required for failover)

A separate authority controls the source execution environment and can make it unable to run again. Acceptable adapter classes to evaluate:

- cloud-provider control plane: terminate/delete the exact source compute instance, then independently query and verify a terminal provider state; revoke or invalidate any mechanism that could recreate the same instance generation;
- bare-metal BMC/Redfish/IPMI: power off the exact host and verify the power state through the management controller, with a policy preventing automatic restart until a new execution generation is granted;
- another infrastructure-specific mechanism with equivalent externally verifiable stop-and-no-resume semantics.

A graceful guest shutdown request, SSH command, worker RPC, or QEMU quit message is not an authoritative fence because a partitioned host may never receive it.

The adapter must identify the exact host/instance generation. A reused hostname or worker ID is not enough.

## Required fence receipt

The controller must obtain and validate a structured receipt from the fencing authority, not from the worker being fenced. Minimum fields:

- authority/provider identity and adapter version;
- immutable source worker and infrastructure instance identity;
- source execution generation / fencing epoch;
- requested fence operation and unique operation ID;
- terminal state and provider-side observation timestamp;
- provider request/result identifier or independently queryable evidence reference;
- cryptographic signature or authenticated provider API result bound to the receipt;
- explicit indication that the old instance generation cannot be restarted under its prior authority.

Unknown, timed-out, pending, or contradictory provider results leave the VM in fencing_uncertain; they do not authorize restore. The controller must be able to re-query the same operation idempotently.

## Controller state machine proposal

1. running -> source_unreachable
2. source_unreachable -> fencing_requested
3. fencing_requested -> fencing_uncertain or fenced
4. fenced -> replica_selected
5. replica_selected -> restore_queued
6. restore_queued -> restore_uncertain or restored_running

Rules:

1. source_unreachable is an observation, not permission to restore.
2. Only a verified Level 2 receipt can move fencing_requested to fenced.
3. A timeout or lost controller response moves to / remains fencing_uncertain; retry by querying the same fence operation, never by assuming success or issuing a new generation blindly.
4. A destination restore command is bound to the source VM ID, source generation, checkpoint blob ID, digest, size, and destination worker.
5. The controller must atomically record the new active generation before accepting new guest execution.
6. Old worker credentials/session epochs are revoked; stale reconnects are denied.
7. If controller durable state cannot establish the latest generation, fail closed.

## Durable authority requirements

The fencing epoch must be monotonic and allocated by a durable compare-and-swap authority. A worker-local SQLite database or a single ephemeral GitHub Actions runner is not sufficient as the only authority for production failover. The authority must survive controller restarts and prevent two controllers from granting the same generation concurrently.

Possible technologies to prototype include a strongly consistent KV/coordination service or a provider control-plane conditional operation. The final choice depends on the actual hosting substrate; no provider is assumed by this design.

## Validation plan before implementation can be called safe

- stale epoch reconnect is rejected;
- replayed and reordered renewals cannot extend an older generation;
- controller restart preserves the highest committed epoch;
- controller split-brain cannot issue two active epochs;
- source partition with QEMU still running does not allow destination restore at Level 0 or Level 1 alone;
- Level 2 provider termination is verified independently before restore admission;
- provider timeout remains fencing_uncertain until queried outcome is known;
- source instance identity reuse cannot validate an old receipt;
- stale worker cannot restart the old VM after fence completion;
- restore and controller restart preserve a single active generation;
- x86-64 and ARM64 worker agents enforce identical protocol semantics.

## Immediate engineering sequence

1. Keep current heartbeat admission gate and uncertain-command quarantine.
2. Define a versioned execution-lease and fence-receipt schema without enabling failover.
3. Prototype Level 1 worker supervisor/epoch enforcement as defense in depth.
4. Select a real Level 2 adapter only after the target hosting environment is known and test credentials/infrastructure exist.
5. Add fault-injection tests for partitions, pause/resume, stale reconnects, controller restart, and provider timeouts.
6. Keep dashboard lost-worker failover disabled until Level 2 proof passes all tests.

## Explicit non-goals

- No Tailscale dependency.
- No claim that heartbeat expiry, a software lease, or an authenticated worker response is physical fencing.
- No automatic failover on GitHub-hosted runners.
- No assumption that a provider instance can be stopped or deleted without provider-specific verification.
- No guest networking exposure as part of this work.


## Receipt contract prototype

The repository now contains a provider-neutral receipt validator and durable fence-operation journal in `experiments/hypercloud/fencing.py`.

The validator requires an explicitly configured trusted authority, exact receipt schema/version, exact worker/instance-generation/operation/epoch binding, a recent provider observation, terminal `fenced` state, explicit `restart_blocked=true`, and a proof accepted by an injected authority-specific verifier. The journal persists `fencing_requested`, `fencing_uncertain`, and `fenced` states and supports idempotent operation IDs and controller restart recovery.

The adapter protocol exposes request and query operations so a provider timeout can be resolved by querying the same operation ID. The coordinator does not call an adapter, start a restore, or authorize failover. A real cloud/BMC adapter, provider credentials, trusted key configuration, and independent provider-side proof verification are still required. The test verifier is only a test fixture and is not suitable for deployment.

**Prototype qualification passed:** full HyperCloud workflow [#53156911450](https://github.com/pirateal/MatrixFlow/actions/runs/53156911450) passed on x86-64 and ARM64, including the receipt schema, authority allowlist, proof-verifier callback, source/operation binding, stale/future timestamp rejection, restart-blocked requirement, idempotent operation journal and uncertain-state recovery tests. This validates the provider-neutral contract only; it does not qualify a real provider adapter.
