# MatrixFlow Remote Compute — Gateway and Worker Architecture

**Status:** Architecture proposal grounded in successful GitHub-hosted CPU experiments  
**Last verified:** 2026-12-25  
**Working branch:** `cache-aware-matrixflow-lab`

## 1. Goal

Make a distributed MatrixFlow compute system look like one computer to a client.

A client connects to one stable gateway address. The gateway knows which workers are currently available, dispatches bounded tasks, and combines their results. Workers may be behind NAT or cloud firewalls; they do not need publicly reachable inbound ports if they maintain authenticated outbound connections to the gateway.

The gateway address is the public front door. Worker addresses remain private implementation details.

## 2. What the experiments established

### Eight independent runner sessions

The eight-worker ring experiment
([run #51790169228](https://github.com/pirateal/MatrixFlow/actions/runs/51790169228))
started eight distinct GitHub-hosted runner jobs. Each worker sent a message to its next ring neighbour and received a message from its previous neighbour. All eight worker checks passed.

That experiment used GitHub's HTTPS API as a shared mailbox. It proved worker coordination through an outbound HTTPS relay, not direct worker-to-worker sockets.

### Direct inbound IP test

The corrected direct-IP probe
([run #51790782696](https://github.com/pirateal/MatrixFlow/actions/runs/51790782696))
started a local HTTP listener on Worker A. Worker A reported egress IP `20.65.227.161`.
Worker B attempted to reach that IP and port `8765`, but the connection timed out
after approximately five seconds (`curl` exit 28).

The listener's local loopback check succeeded. Therefore the failed remote connection was not evidence that the HTTP server itself had failed to start.

### Reverse-tunnel round trip

The NAT traversal experiment
([run #51791705267](https://github.com/pirateal/MatrixFlow/actions/runs/51791705267))
used a Cloudflare Quick Tunnel from Worker A's loopback service.

Worker B discovered the temporary HTTPS hostname through a short-lived GitHub issue comment, then sent an authenticated HTTPS request through the public endpoint. Worker A's service returned the request nonce; Worker B validated it.

Recorded peer results:

- Public IPv4 health check: PASS
- HTTP status: 200
- Request: 126 bytes
- Response: 221 bytes
- Matching nonce validation: PASS
- Request and reply through the tunnel: PASS
- Gateway process shutdown: PASS
- Temporary rendezvous cleanup: PASS

All four jobs — rendezvous, gateway, peer, and cleanup — completed successfully.

This verifies bidirectional **application traffic through a relay/tunnel**. It does not alter the runner's NAT configuration and does not prove direct peer-to-peer connectivity.

## 3. Proposed logical topology

```text
                    MatrixFlow client
                           |
                           | one stable HTTPS endpoint
                           v
                 +-----------------------+
                 | MatrixFlow Gateway    |
                 |                       |
                 | - client API          |
                 | - worker registry     |
                 | - task scheduler      |
                 | - result collector    |
                 | - authentication      |
                 +-----------------------+
                    ^   ^   ^   ^   ^
                    |   |   |   |   |
          outbound authenticated worker sessions
                    |   |   |   |   |
              +-----+   |   |   |   +-----+
              v         v   v   v         v
           Worker 0  Worker 1 ...      Worker 7
           CPU agent CPU agent          CPU agent
```

The arrows from workers to the gateway are established outbound connections. The gateway can send task frames back over those already-established sessions. A client does not need to know a worker's public egress IP.

## 4. Components

### Client

A terminal or local MatrixFlow application connects to the gateway using one hostname or IP address. It submits a task, queries cluster status, and retrieves results.

Possible command interface:

```text
matrixflow connect <gateway-host>
matrixflow status
matrixflow workers
matrixflow submit matmul --size 256
matrixflow task <task-id>
matrixflow disconnect
```

These are proposed commands, not implemented CLI commands yet.

### Gateway

The gateway should run on a persistent host or cloud service with a stable public endpoint. It should:

1. Authenticate clients and workers.
2. Maintain a worker registry with worker ID, capabilities, health, and available slots.
3. Accept task descriptions and input references.
4. Partition work and dispatch tasks to selected workers.
5. Track deadlines, acknowledgements, retries, and task ownership.
6. Collect results and validate task IDs, ranges, and checksums.
7. Reconstruct the final result and return it to the client.

The gateway is a control-plane and routing service. It should not perform heavy numerical work unless acting as a fallback worker.

### Worker agent

Each worker runs a small MatrixFlow agent. On startup it:

1. Creates an outbound TLS connection to the gateway.
2. Authenticates using a unique, short-lived worker credential.
3. Registers its worker ID and capabilities.
4. Sends heartbeats and health information.
5. Receives task frames over the established connection.
6. Executes only the allowed MatrixFlow task types.
7. Returns a result frame with task ID, partition coordinates, byte count, and checksum.

A worker must not expose a general-purpose remote shell through the tunnel.

## 5. Control plane and data plane

Keep coordination messages separate from bulk tensor data.

**Control plane:**

- Worker registration and heartbeat
- Task assignment and acknowledgement
- Cancellation and timeout messages
- Completion and error reporting
- Worker membership and health

**Data plane:**

- Matrix/tensor input blocks
- Model-weight tiles
- Partial output blocks
- Checksums and result metadata

The GitHub issue-comment mailbox was sufficient for small coordination messages, but it is not suitable for tensor payloads or a production task bus. A persistent gateway session should carry control frames, while larger data blocks use bounded HTTPS uploads/downloads or a purpose-built streaming transport.

For large model or tensor data, use content-addressed blocks and checksums. Avoid repeatedly shipping the same immutable block to workers that already have it cached.

## 6. Connection and framing design

For the first durable implementation, use TLS-protected WebSocket or gRPC streams over TCP port 443. Both can operate through ordinary outbound HTTPS-friendly network paths, depending on the network and proxy policy.

Suggested frame envelope:

```json
{
  "protocol": "MFRC/1",
  "type": "TASK",
  "task_id": "task-unique-id",
  "worker_id": "worker-03",
  "sequence": 17,
  "deadline_ms": 30000,
  "payload_ref": "sha256:<content-hash>"
}
```

This is an illustrative message shape, not a frozen protocol specification.

Every task/result should carry:

- Protocol version
- Unique task ID
- Worker ID
- Sequence number
- Operation name
- Input and output block references
- Partition coordinates
- Deadline
- Payload length
- Checksum

Use bounded message sizes, explicit timeouts, backpressure, and idempotent task IDs. A reconnect must not cause an already-completed task to be counted twice.

## 7. NAT and network interpretation

NAT traversal in this experiment means **reverse connectivity through an outbound-established tunnel**.

It does not mean:

- Editing the cloud provider's NAT table
- Opening an inbound security-group rule
- Assigning each temporary runner a static public IP
- UDP hole punching
- Direct peer-to-peer TCP between runners

The Cloudflare Quick Tunnel used for the experiment created a temporary public hostname and forwarded requests through a connector started by Worker A. This is useful for validation, not a permanent service endpoint.

For production, choose one of these gateway deployment patterns:

1. A small cloud VM with a static public IP and DNS name.
2. A persistent service behind a managed HTTPS load balancer.
3. A named tunnel from a persistent gateway host to a managed public edge.

Workers should connect outward to the persistent gateway. Quick Tunnels should remain development-only.

## 8. Security requirements

The proof-of-concept server deliberately binds to loopback, exposes one bounded echo operation, limits request bodies to 4 KiB, and does not execute commands or proxy arbitrary destinations.

A production worker network needs stronger protections:

- Unique identity and credential per worker; no shared permanent token.
- TLS for all sessions and credential rotation.
- Worker allowlists and operation allowlists.
- No remote shell or arbitrary code execution via the gateway protocol.
- Strict input-size, concurrency, and rate limits.
- Task deadlines and memory/CPU quotas.
- Signed or authenticated task envelopes.
- Checksums and validation of worker outputs.
- Audit logs that do not record secrets.
- Revoke worker credentials when a runner exits.

GitHub-hosted runners are ephemeral. They should be treated as disposable workers, not as the always-on gateway.

## 9. Next implementation milestones

### Milestone A — Eight-worker tunnel registration

- Start eight bounded worker jobs.
- Have each worker establish its own authenticated outbound session to one persistent gateway.
- Register eight unique worker IDs.
- Verify all eight heartbeat records concurrently.
- Send a broadcast health-check message and collect eight acknowledgements.
- Keep per-worker logs and a hard workflow timeout.

**Acceptance:** one gateway observes eight simultaneously connected worker sessions and receives eight distinct acknowledgements.

### Milestone B — Task dispatch

- Implement a small task queue and worker state machine.
- Dispatch one independent task to each worker.
- Return task IDs, result sizes, and checksums.
- Simulate one worker disconnect and verify retry or reassignment.

**Acceptance:** all eight task results are accounted for exactly once, with deterministic reconstruction.

### Milestone C — Distributed matrix operation

Start small and CPU-bounded: an INT8 matrix workload with output rows partitioned across workers. Compare the reconstructed matrix against a conventional reference result.

Measure separately:

- Single-worker compute time
- Per-worker compute time
- Gateway scheduling time
- Input transfer bytes
- Result transfer bytes
- End-to-end elapsed time
- Reconstruction and validation time

Do not claim a speedup unless the end-to-end measurement beats the comparable single-worker baseline.

### Milestone D — Stable MatrixFlow endpoint

Move the gateway from temporary GitHub Actions infrastructure to a persistent host with a stable public hostname or IP. Keep GitHub runners as workers that dial out to it.

## 10. Current status summary

| Capability | Status |
|---|---|
| Eight separate GitHub CPU runner sessions | Verified |
| Eight-worker message ring via GitHub API relay | Verified |
| Direct inbound to a runner egress IP | Timed out |
| Temporary outbound-established reverse tunnel | Verified |
| Two-worker bidirectional HTTP request/reply through tunnel | Verified |
| Eight workers simultaneously attached to one tunnel gateway | Not yet tested |
| Distributed numerical task execution through tunnel | Verified — 1,024×1,024 INT8 MatVec, exact reconstruction |
| Persistent gateway and stable public IP/hostname | Not yet deployed |

## Engineering conclusion

MatrixFlow has demonstrated the two networking building blocks needed for the next distributed-compute stage:

1. Eight independent hosted CPU workers can coordinate through an outbound HTTPS relay.
2. A separate worker can send a request to a service behind another worker's inbound restriction and receive a reply through an outbound-established tunnel.

The next meaningful proof is to combine these into one persistent gateway and show eight simultaneous authenticated worker sessions. Only after that should the project benchmark distributed MatrixFlow numerical workloads.


## 11. Verified eight-worker milestone

The eight-worker reverse-tunnel workflow passed in
[run #51796182311](https://github.com/pirateal/MatrixFlow/actions/runs/51796182311).

The gateway hosted Worker 0 locally; seven separate worker jobs registered remotely. All eight workers received their assigned raw INT8 matrix rows, computed partial outputs using the native C kernel, and returned checksummed results. The gateway reconstructed the 1,024-element output and compared it against its serial reference.

The latest performance artifact reports:

- Registration spread: 2,549.077 ms.
- Time from all-worker registration/broadcast to last result: 490.690 ms.
- Mean worker task-wait time: 1,234.649 ms.
- Mean native C compute time per worker: 0.135 ms.
- Mean Python reference compute time per worker: 8.987 ms.
- Weighted local native-C/Python kernel speed ratio: 66.697×.
- Seven remote TLS sessions, one per remote worker.
- Four HTTP requests per worker in the then-current protocol.

The 66.697× figure compares a C kernel with a Python loop on each worker. It is not a distributed speedup. The workload is intentionally small; network scheduling and transport still dominate over native compute.

See [PERFORMANCE_ANALYSIS.md](PERFORMANCE_ANALYSIS.md) for the measured breakdown and the planned reduction from four worker requests to three.


## 12. OIDC identity for temporary GitHub workers

The initial eight-worker experiment put a shared bearer credential in a public GitHub issue comment for the short period needed for worker discovery. That design was useful as a prototype but should not be retained.

The current branch replaces the shared credential with GitHub Actions OIDC:

- The issue comment contains only the temporary gateway URL.
- Each workflow job obtains its own JWT for audience `mfrc-matrixflow`.
- The gateway validates the signature against GitHub's JWKS and enforces repository, repository ID, ref, workflow reference, run ID, runner environment, event, issuer and audience.
- Invalid claims, signature errors and JWKS failures deny access.

The OIDC verifier and offline tests passed in unit run #51798660185. Live eight-worker authentication through the temporary public tunnel is being checked in run #51798769396; do not treat that as verified until its jobs succeed.

For a persistent production gateway, replace run-scoped OIDC authorization with a durable worker enrollment and revocation model, but keep the same fail-closed identity checks.
