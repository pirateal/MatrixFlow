# MatrixFlow Network Reverse Controller

**Technology:** MatrixFlow Network Reverse Controller  
**Protocol:** MatrixFlow Controller Protocol 1 (MFC1)  
**Project:** MatrixFlow — pirateal/MatrixFlow  
**Design origin:** MatrixFlow project owner  
**Documented:** 26 December 2026  
**Status:** Working research prototype; eight-node bidirectional application mesh verified

> **Attribution.** The MatrixFlow Network Reverse Controller is a MatrixFlow project technology and design originated by the project owner. The controller architecture, identity-based routing model, MFC1 binary message envelope, mailbox/acknowledgement state machine, and their integration into MatrixFlow are recorded here as MatrixFlow work. External projects and hosted services are identified below only as implementation dependencies or test infrastructure; they are not the origin of the MatrixFlow controller design.

## 1. The invention

The MatrixFlow Network Reverse Controller is a network-control architecture for coordinating computers and users that are behind NAT, carrier NAT, corporate firewalls, cloud security boundaries, or other networks where unsolicited inbound connections are unavailable.

Instead of asking the controller to connect inward to every machine, each machine establishes communication outward to a known MatrixFlow controller. The controller associates the authenticated connection or polling identity with a logical node ID. It can then route commands, messages, task descriptions, binary data and results back to that node through the return path of the node's own outbound communication.

The important inversion is:

- Conventional inbound model: a peer must be reachable at an address and port before another peer can contact it.
- MatrixFlow reverse-controller model: each peer reaches outward to the controller; the controller knows the peer's identity and returns addressed work through the peer's established outbound communication path.

This removes the requirement for every participating computer to expose a public listening port or have its NAT mapping configured. The design does not depend on knowing a worker's public egress IP as an inbound destination.

The controller is both a **network coordinator** and a **logical message switch**. It provides a stable place to authenticate nodes, track membership, route messages, acknowledge delivery and later dispatch MatrixFlow compute work.

## 2. Original MatrixFlow design elements

The MatrixFlow contribution is the architecture and its protocol/state model as implemented in this project:

1. **Reverse control relationship.** Nodes initiate outward communication; the controller routes addressed work back to them through that return path.
2. **Identity-based routing.** A node is addressed by an authenticated MatrixFlow identity, not by its temporary private IP, public egress IP, or NAT port mapping.
3. **MFC1 binary envelope.** A compact versioned header describes sender, recipient, message identity, sequence and content type while preserving the payload as raw binary bytes.
4. **Recipient mailboxes.** The controller queues messages for a destination identity, including when that recipient is not polling at that exact moment.
5. **Acknowledgement and retry.** A message remains the active delivery until the recipient acknowledges its message ID. This supplies at-least-once delivery semantics.
6. **Integrity and idempotency.** Payload length and SHA-256 are checked; repeated message IDs do not create a second queued message.
7. **Identity-bound permissions.** The authenticated identity determines the sender. Explicit allow-lists constrain which identities may address which other identities.
8. **One-to-many control.** The same controller can address one worker, broadcast to a set of workers, or coordinate all-to-all message exchange.
9. **Compute/network convergence.** The same addressing and return-path model can carry MatrixFlow tasks, tensor tiles, model blocks, partial results, health reports and ordinary user messages.

The design is not limited to the current Python HTTP prototype. MFC1 is a first application protocol over the architecture. The controller can later use persistent WebSocket, gRPC, QUIC, or another transport without changing the central identity-and-routing model.

## 3. Logical architecture

    User / MatrixFlow client A                  User / worker B
    --------------------------                  ----------------
    MatrixFlow agent                            MatrixFlow agent
    identity: node-A                             identity: node-B
             |                                           |
             | outbound authenticated connection         | outbound authenticated connection
             | HTTPS / MFC1 frames                       | HTTPS / MFC1 frames
             v                                           v
       +-------------------------------------------------------+
       |            MATRIXFLOW NETWORK REVERSE CONTROLLER      |
       |                                                       |
       |  identity verifier       node registry / presence     |
       |  access-control rules    recipient mailboxes          |
       |  message router          task / result routing        |
       |  ACK and retry state     binary-frame validation       |
       +-------------------------------------------------------+
                   |                         |
                   | return delivery         | return delivery
                   v                         v
             node-A mailbox             node-B mailbox

The topology is physically **hub-and-spoke**: agents talk to the controller. It is logically **peer-addressable**: any permitted identity can address another identity. A full logical mesh does not require a full set of direct socket connections between all machines.

This distinction is central to the invention. The MatrixFlow controller supplies the return path and routing function that direct peer networking would otherwise require each NAT-constrained node to provide.

## 4. Message flow

A typical node-to-node exchange works as follows:

1. Node A creates an outbound connection to the MatrixFlow controller.
2. Node A proves its identity. The controller maps that authenticated identity to node-A.
3. Node B independently connects outward and authenticates as node-B.
4. Node A submits an MFC1 message addressed to node-B.
5. The controller checks the sender identity, recipient identity, access-control rule, frame size and payload digest.
6. The controller places the frame in B's recipient mailbox and assigns a recipient sequence number.
7. Node B polls through its own outbound path. The controller returns B's pending frame.
8. Node B validates the frame and payload, processes it, and acknowledges the message ID.
9. The controller retires the in-flight item and may deliver the next queued message.

The controller does not need to open an inbound port on Node B. The message reaches B through B's own outbound request/response path.

For the first prototype, the client uses HTTPS requests and long polling. The controller keeps the active item available until an explicit ACK. A later persistent stream transport can push frames immediately over the outbound session.

## 5. MFC1 binary frame

MFC1 is the MatrixFlow Controller Protocol 1 message envelope. It is deliberately distinct from the compute experiment's existing MFR1 task frame.

    +--------------------+-------------------------+-------------------+
    | 4-byte magic MFC1  | 4-byte header length    | JSON metadata     |
    +--------------------+-------------------------+-------------------+
    | raw binary payload (unchanged; not Base64 encoded)                |
    +-------------------------------------------------------------------+

The header length is network byte order (big-endian). The current implementation uses a bounded JSON metadata header followed by the exact payload bytes.

Typical metadata fields:

| Field | Purpose |
|---|---|
| protocol | MFC1 protocol identifier |
| version | Message-envelope version |
| message_id | Unique idempotency and acknowledgement key |
| from | Authenticated sender identity |
| to | Intended recipient identity |
| sequence | Per-recipient ordering number |
| content_type | Text, tensor, model block or opaque binary type |
| payload_bytes | Exact payload length |
| sha256 | Payload integrity digest |

The receiver validates the magic, header bounds, metadata, payload length and SHA-256 before it accepts the payload. The message data stays in binary form.

## 6. Controller state and delivery semantics

The first implementation maintains:

- User/node identity configuration.
- Per-identity authentication configuration.
- Explicit sender-to-recipient allow-lists.
- Last-seen time and basic presence state.
- Per-recipient message queue.
- One in-flight item per recipient.
- Sequence counters.
- Accepted message IDs for duplicate suppression.
- Aggregate queued, delivered and acknowledged counters.

The delivery contract is **at least once**, not exactly once. Until acknowledged, a message can be returned again. Consumers must therefore use message IDs to make their own processing idempotent, especially for compute tasks or operations with side effects.

The current prototype uses in-memory mailboxes. A controller restart loses pending messages. Durable storage, expiry, replay protection across restarts, and multi-controller replication are future engineering work.

## 7. Identity and security model

The research implementation supports two authentication modes:

- Long random local tokens for isolated development and local tests.
- Short-lived GitHub Actions OIDC identities for cross-runner experiments.

For the live tests, Alice, Bob and each worker use separate OIDC audiences, such as mfc-user-alice, mfc-user-bob and mfc-user-worker-3. The controller verifies the token signature and relevant issuer, audience, repository, repository ID, branch, workflow reference and run ID claims. It derives the sender identity from the verified token; it does not trust a sender name asserted by the payload.

The implementation deliberately has no general-purpose remote shell or arbitrary destination proxy. Messages are bounded, identities are explicit, and each sender is restricted by an allow-list.

SHA-256 protects against accidental corruption; it does not encrypt the data or authenticate the sender independently. TLS protects the client-to-controller transport in the public-tunnel tests. A public multi-user deployment must add end-to-end authenticated encryption, secure key enrollment, durable storage, token revocation, rate controls, audit protections and operational monitoring.

The current controller binds to loopback in the prototype. The public tunnel supplies a temporary HTTPS entry point; the plaintext origin is not exposed directly.

## 8. Verified experimental evidence

The MatrixFlow implementation has moved beyond a design diagram. The following GitHub Actions runs provide reproducible evidence.

### Two independent users

- [Run #51804739186 — two-user NAT relay](https://github.com/pirateal/MatrixFlow/actions/runs/51804739186)
- Three independent runner environments hosted the controller, Alice and Bob.
- Alice sent a 16 KiB binary payload.
- Bob received and checked the exact bytes and SHA-256 digest, then acknowledged the message.
- Alice and Bob used separate OIDC identities.
- The temporary gateway and rendezvous issue were cleaned up.

An earlier successful run is [#51804381481](https://github.com/pirateal/MatrixFlow/actions/runs/51804381481).

### Eight-node bidirectional logical mesh

- [Run #51804739203 — eight-worker bidirectional mesh](https://github.com/pirateal/MatrixFlow/actions/runs/51804739203)
- Eight separate GitHub-hosted runner environments participated.
- Worker 0 ran alongside the controller; seven more workers connected remotely.
- Every worker sent one unique binary message to each of the other seven workers.
- Every message was checked by the receiver and acknowledged.

| Acceptance measure | Result |
|---|---:|
| Authenticated identities | 8 |
| Directed messages queued | 56 |
| Messages delivered | 56 |
| Acknowledgements | 56 |
| Workers online at final report | 8 |
| Full logical peer directions exercised | 56 of 56 |
| Gateway and cleanup jobs | PASS |

This is a full logical application mesh carried by one reverse controller, not 56 direct TCP connections.

### Protocol and authentication suite

[Run #51804739182 — controller protocol tests](https://github.com/pirateal/MatrixFlow/actions/runs/51804739182) passed 16 tests, including:

- MFC1 binary frame round trip and truncated-frame rejection.
- Two-user send, receive and ACK.
- All eight local agents exchanging messages with all seven peers.
- ACL enforcement and sender-spoof rejection.
- Duplicate suppression and mailbox bounds.
- Admin-only aggregate reporting.
- OIDC audience, signature, repository, workflow and run-claim validation.

### Earlier MatrixFlow compute transport

The reverse-controller family also builds on the earlier MatrixFlow compute-gateway experiments. The eight-worker NAT tunnel compute experiment delivered raw INT8 matrix partitions to workers and collected checksummed results. See [NAT traversal experiment results](../nat_traversal/RESULTS.md) and [remote compute architecture](../nat_traversal/REMOTE_COMPUTE_ARCHITECTURE.md). This compute gateway and the MFC1 user/worker message controller are related layers, not identical protocol implementations.

## 9. What this technology is — and is not

**It is:**

- A MatrixFlow-defined reverse communication and routing architecture.
- A way to identify and address NAT-constrained nodes without their public inbound IP/port.
- A controller-mediated return path for messages, work assignments and results.
- A logical peer network built over outbound node-to-controller paths.
- A reusable control plane for MatrixFlow distributed compute and multi-user communication.

**It is not yet:**

- A transparent IP VPN or general-purpose layer-3 router.
- A direct TCP/UDP hole-punching implementation.
- A requirement that every pair of peers have direct sockets.
- A production-hosted always-on service.
- A durable, end-to-end encrypted public messaging platform.

These are deliberate scope boundaries for the first validated architecture.

## 10. Third-party infrastructure versus MatrixFlow technology

The live prototype uses external components for specific infrastructure functions:

| Component | Role in the experiment |
|---|---|
| Cloudflare Quick Tunnel / cloudflared | Temporary public HTTPS ingress and reverse tunnel to the controller's loopback service |
| GitHub Actions | Disposable independent compute environments used as users/workers |
| GitHub OIDC | Short-lived test identities and signed claims |
| Python standard library | Prototype HTTP server, client and concurrency primitives |

These components supply infrastructure or implementation primitives. They do not define the MatrixFlow identity-routing model, MFC1 envelope, mailbox/ACK state machine, worker/user addressing, or the MatrixFlow reverse-controller architecture.

## 11. Next development stages

1. **Persistent node sessions:** replace repeated long polling with a resilient outbound WebSocket/gRPC/QUIC session while preserving the same identity and MFC1 routing contracts.
2. **Durable mailboxes:** persist message queues, ACK state, expiry and deduplication across controller restarts.
3. **End-to-end security:** add authenticated encryption so the relay cannot inspect user or model payloads.
4. **Node discovery and enrollment:** provide user invitations, worker registration, capability declarations and access-control administration.
5. **Compute-plane integration:** route MatrixFlow FP4/INT4/INT8 tensor tiles, model shards, activations and partial results through worker identities.
6. **Performance measurement:** separately measure connect latency, message round-trip latency, payload throughput, aggregate fan-out, queue delay and compute time.
7. **Controller resilience:** test reconnects, worker disappearance, retries, duplicate submissions, backpressure, controller failover and multiple relay gateways.

The next compute milestone is to route a small MatrixFlow binary tensor task through this controller and return the exact numerical result. Only after end-to-end measurements should distributed compute speedup be claimed.

## 12. Project record

This document records the MatrixFlow Network Reverse Controller as a MatrixFlow project technology and establishes the implementation boundary, protocol, architecture, test evidence and remaining work. Preserve this document and the linked workflow logs with future revisions so the evolution of the technology remains traceable.

**Primary implementation:** [experiments/network_controller](README.md)  
**Related compute transport:** [experiments/nat_traversal](../nat_traversal/README.md)  
**Eight-worker test workflow:** [matrixflow-eight-worker-mesh.yml](../../.github/workflows/matrixflow-eight-worker-mesh.yml)
