# MatrixFlow Live Storage Lattice — Controller and Node Architecture (Research Draft)

Status: architecture draft for the computational-storage research programme. This document defines target boundaries and experiment sequence; it does not claim that a live storage network is already implemented.

## 1. System shape

The lattice is a set of authenticated storage nodes coordinated by one active controller and one or more standby controllers. Nodes may be persistent servers, workstations or provisioned storage hosts. Ephemeral GitHub Actions runners are compute/test workers only and must never be treated as durable storage.

Separate three planes:

- **Control plane:** node identity, discovery, capabilities, placement, leases, manifests, generations, policy, health, repair scheduling and controller failover.
- **Data plane:** authenticated block transfer, read/write streams, replication, parity fragments, repair fragments and integrity verification.
- **Compute plane:** bounded codec execution, reversible transforms, neural prediction, entropy coding, hash calculation and optional in-place repair contributions.

The controller should not need to relay every byte when two nodes can communicate directly. It coordinates authorization and routing, then prefers direct authenticated peer transfer; controller relay remains a supported fallback.

## 2. Storage object model

A logical object is divided into independently addressable logical blocks. The initial target block size remains 256 KiB, with 4 KiB tiles inside adaptive records.

Each committed block generation has:
- object ID and logical coordinates;
- monotonically increasing generation;
- original logical length and SHA-256;
- representation ID and format version;
- bounded transform/model/dictionary registry IDs;
- representation payload length and payload digest;
- physical fragment locations and redundancy policy;
- commit sequence and durable acknowledgement set.

The manifest is the authoritative mapping from logical block generation to one or more physical records/fragments. Physical locations may change during repair without changing the logical object identity. Manifests and journals must themselves be replicated and integrity checked.

## 3. Representation pipeline

Write path:

1. Authenticate the client or agent and authorize the operation.
2. Split the byte stream into fixed or content-defined chunks. Keep fixed 256 KiB blocks as the deterministic baseline; evaluate content-defined chunking separately.
3. Hash the original bytes and classify the block/tile characteristics.
4. Evaluate bounded candidates: raw, formula/seed/residual, adaptive tiles, single/double/triple winds, integer neural residual, and dictionary/dedup references.
5. Charge every descriptor, transform ID, model/dictionary amortization, index and framing byte.
6. Select the smallest candidate under CPU, memory, latency and policy limits; always preserve raw fallback.
7. Apply redundancy to the selected stored representation (replication or parity). Do not apply erasure coding to an uncommitted or unverified compressed payload.
8. Place fragments on distinct failure domains where possible.
9. Persist manifest/journal updates and require the configured durable acknowledgement policy before reporting success.

Read path:

1. Resolve the requested logical address and generation through the manifest.
2. Fetch an available replica or enough parity fragments.
3. Verify fragment and representation digests.
4. Decode using the exact registered bounded codec/model version.
5. Reverse transform chains in reverse order.
6. Verify original logical length and original SHA-256 before returning bytes.
7. If a fragment is missing or corrupt, schedule repair and try another valid copy/repair set.

## 4. Node protocol (proposed message families)

All messages are versioned, authenticated, length-bounded and replay-protected. Data frames include request ID, object/block generation, fragment ID, offset, length and digest.

Control messages:
- HELLO / AUTH / NODE_CAPABILITIES
- HEARTBEAT / HEALTH_REPORT
- REGISTER_ROUTE / ROUTE_UPDATE
- LEASE_REQUEST / LEASE_GRANT / LEASE_RENEW
- PLACEMENT_PROPOSE / PLACEMENT_COMMIT
- MANIFEST_GET / MANIFEST_PUT
- REPAIR_PLAN / REPAIR_STATUS
- CONTROLLER_EPOCH / STANDBY_SYNC

Data messages:
- BLOCK_PUT_BEGIN / BLOCK_PUT_DATA / BLOCK_PUT_COMMIT
- BLOCK_GET / BLOCK_DATA / BLOCK_END
- FRAGMENT_PUT / FRAGMENT_GET
- REPAIR_CONTRIBUTION
- VERIFY_REQUEST / VERIFY_RESULT

Every request has a bounded maximum size, timeout, idempotency key and explicit result. Partial writes remain uncommitted until a verified commit record exists. Duplicate requests must not create duplicate generations.

## 5. Placement and repair

The placement policy should account for:
- node capacity and reserved headroom;
- persistent versus ephemeral status;
- architecture and supported decoder registries;
- measured encode/decode and checksum throughput;
- cache topology for compute placement;
- network bandwidth, latency and route stability;
- failure-domain separation;
- repair bandwidth and remaining redundancy.

Start with simple replication and XOR parity experiments before more advanced erasure codes. Measure the storage-versus-repair-bandwidth tradeoff. Network coding and regenerating-code research shows that repair can sometimes be performed by combining functions from surviving fragments instead of reconstructing an entire object at a replacement node; this is a candidate optimization, not an assumption for the first implementation.

## 6. Controller consistency and failover

Use a durable, append-only metadata journal with monotonically increasing controller epochs. Standby controllers follow committed metadata and verify checkpoints. A new active controller must acquire a valid lease/epoch before issuing writes. Nodes reject stale controller epochs and stale placement leases.

Do not allow two active controllers to commit conflicting generations. The initial prototype should use a single-writer lease and replicated journal/checkpoint protocol; formal consensus or a proven consensus library must be evaluated before claiming split-brain safety. Failover tests must include network partitions, delayed messages, controller restart and stale standby state.

## 7. Security and integrity

- Mutual authentication between controllers and nodes.
- Per-node identity and scoped permissions.
- Encrypted transport and authenticated messages.
- Replay protection, request IDs and bounded parser inputs.
- Signed/versioned codec registry metadata.
- No dynamic imports, eval, shell execution or arbitrary model code in decoders.
- Hash original logical bytes as well as stored payloads/fragments.
- Treat a checksum mismatch as corruption; never silently return partially verified data.
- Audit every placement, read, write, repair and controller-role transition.

## 8. Staged live-lattice experiments

1. Two persistent local nodes: exact authenticated block put/get and manifest rebuild.
2. Two-node direct transfer plus controller relay fallback.
3. Three nodes: replication, node loss and automatic repair.
4. Four nodes: stripe/parity experiments and partial-fragment repair.
5. Two controllers: standby journal sync, lease/epoch failover and split-brain tests.
6. Heterogeneous x86-64 and ARM64: identical representation bytes and cross-architecture decode.
7. Integrate bounded representation selection after standalone codecs have stable formats.
8. Long-duration churn test with integrity audits and durable recovery after restart.

## 9. Non-goals and safety rails

- No assumption that all nodes are always online.
- No use of CI runners as persistent storage.
- No unbounded transform-chain search or untrusted decoder execution.
- No silent format migration.
- No claims of compression for incompressible random data.
- No main-branch merge without explicit approval.

The live network should be built around the existing authenticated MatrixFlow networking layer, not a new unrelated overlay or a third-party mesh dependency.
