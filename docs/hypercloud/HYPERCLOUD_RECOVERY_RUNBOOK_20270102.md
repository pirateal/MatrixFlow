# HyperCloud recovery operator runbook

**Date:** 2027-01-02  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Scope:** controlled recovery only. This runbook does not authorize automatic failover.

## Safety rules

- Do not infer that a worker is powered off, fenced, or unable to resume from a missed heartbeat, failed SSH connection, expired application lease, or stale dashboard status.
- Do not manually requeue an `uncertain` VM command. Preserve its command ID, worker pin, lease epoch, operation and controller database.
- Do not restore a replica while the source worker may still execute the original guest.
- Do not treat a worker's authenticated inventory report as hardware attestation.
- Keep guest networking disabled during recovery qualification.
- If the infrastructure authority cannot prove the exact instance generation is stopped **and restart-blocked**, stop. Leave the VM unavailable rather than risk split-brain.
- Never use a test/fake receipt verifier in production.

## 1. Capture the incident

Record, without modifying state:

1. Controller identity and current database backup/checksum.
2. VM ID, source worker ID, source infrastructure instance ID and instance generation.
3. Current VM inventory state and last worker heartbeat.
4. All related command IDs, operation types, queue states, worker lease epoch/ID/sequence and timestamps.
5. Checkpoint command ID, blob ID, source VM ID, architecture, byte size and SHA-256.
6. Replica locations and their verification results.
7. Any provider/BMC operation ID and raw provider response, stored securely.

Do not put bearer tokens, provider credentials, private keys or raw secrets in incident logs.

## 2. Classify the command

- `completed`: accept only after controller-side result validation and matching durable evidence.
- `queued`: may be inspected; do not change worker pin or payload during an incident.
- `leased`: determine whether the worker may still be executing. Do not reclaim solely on timeout.
- `uncertain`: quarantine. Use the operation-specific evidence reconciliation path; if it cannot prove a safe result, leave it uncertain.
- `failed`: inspect the recorded failure and any side effects before retrying.

Restore reconciliation must bind the deterministic VM identity, exact manager spec, allowlisted image paths, checkpoint manifest, replica verification, disk size and SHA-256, current guest process state and guest-ready marker. An absent manager record is not proof that restore did not execute.

## 3. Fence the source before any lost-worker restore

The fencing authority must be independent of the worker's ordinary network/control plane. Before proceeding, verify all of the following against the exact source instance generation:

- The authority identity is on the controller's explicit trust allowlist.
- The provider/BMC operation is terminal and independently queryable by its operation ID.
- The receipt binds worker ID, infrastructure instance ID, instance generation, source execution epoch and operation ID.
- The evidence is fresh, authenticated and validated using the real authority's trust material.
- The source is stopped and the authority has prevented the same instance generation from restarting or resuming.
- A replacement instance cannot accidentally reuse the same identity/generation tuple.

A generic `PowerState=Off` observation is insufficient if the old instance can be restarted or if the observation is for a different generation. If the authority cannot establish restart blocking, **do not fail over**.

## 4. Verify a destination replica

- Select only a replica with a complete checkpoint manifest.
- Verify checkpoint kind, source VM ID, guest architecture, total size and SHA-256.
- Run the storage verification operation and independently verify the restored disk digest.
- Ensure the destination worker architecture matches.
- Use a new deterministic destination VM identity and never overwrite an existing disk.
- Keep guest networking disabled until the recovery is explicitly approved and separately qualified.

## 5. Reconcile and record

- Use the authenticated controller/worker reconciliation flow; do not accept caller-supplied worker identity.
- Accept completion only when the exact operation-specific schema and pinned-worker evidence pass.
- Preserve ambiguous outcomes as `uncertain`.
- Record the fence receipt reference, checkpoint receipt, destination worker, destination VM ID, digest, size and guest-ready evidence.
- Confirm the source inventory remains fenced/stopped and only one destination VM is admitted.

## 6. Stop conditions

Stop and escalate if any evidence is missing, stale, contradictory, untrusted or cannot be independently queried; if the source may resume; if a disk digest differs; if a replica cannot be verified; if the destination VM identity already exists; or if controller state cannot be reconciled without guessing.

## Qualification boundary

The worker execution lease, independent host supervisor and provider-neutral receipt journal are qualified as cooperative safety mechanisms on x86-64 and ARM64. They are not a deployed infrastructure fence. The real provider/BMC adapter, its credentials/trust configuration, and end-to-end lost-worker failover remain separate qualification requirements. GitHub-hosted runner qualification does not prove durable service availability after runners recycle.
