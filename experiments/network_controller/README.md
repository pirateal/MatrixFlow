# MatrixFlow Network Controller — User Relay Prototype

**Status:** eight-worker MFC1 mesh and real two-runner MVTCP UDP/TCP overlay validated; eight concurrent TCP streams SHA-256 verified, including a deliberately dropped TCP segment and observed retransmission.  
**Protocol:** MFC1  
**Branch:** cache-aware-matrixflow-lab

**Engineering handoff/test history:** [MATRIXFLOW_MVTCP_TEST_LOG.md](MATRIXFLOW_MVTCP_TEST_LOG.md) — exact run IDs, hashes, test design, current state, limitations and next steps.

## MatrixFlow technology record and attribution

This implementation is the working prototype of the **MatrixFlow Network Reverse Controller**, a MatrixFlow project technology originated by the project owner. The formal architecture, original design elements, MFC1 message framing, identity/routing model, delivery state machine, experiment boundary and verified test evidence are documented in [MATRIXFLOW_NETWORK_REVERSE_CONTROLLER.md](MATRIXFLOW_NETWORK_REVERSE_CONTROLLER.md).

Cloudflare, GitHub Actions, GitHub OIDC and Python are used as infrastructure or implementation components in the experiments. They are not the source of the MatrixFlow reverse-controller architecture or MFC1 routing/state design.

## Why a controller may be simpler than direct peer networking

The Petals/libp2p experiments showed that a worker can discover a peer through a public relay, but application-level Hivemind RPCs still reset before reaching the registered handler.

MatrixFlow already has a different, simpler pattern: each machine creates an outbound HTTPS connection to a gateway. The gateway routes a bounded binary message back over that established connection. No client needs a public inbound port, a configurable NAT table, or a direct IP address for another user.

The existing eight-worker compute gateway has used this pattern for binary INT8 task delivery and checksummed result return. Earlier full-cluster runs verified eight workers registering, receiving binary matrix partitions and returning correct partial results through one public tunnel gateway. A later regression run showed that the live tunnel/poll path still needs reliability work, so this new user relay is an isolated prototype rather than a claim that the full system is production-ready.

## Logical topology

    Alice's device                       Bob's device
    --------------                       -------------
    MatrixFlow agent                     MatrixFlow agent
          |                                    |
          | outbound HTTPS                     | outbound HTTPS
          v                                    v
       +------------------------------------------------+
       |             MatrixFlow Network Controller      |
       |                                                |
       |  identity + ACL     recipient mailboxes        |
       |  message router     ACK / retry / limits       |
       +------------------------------------------------+

The controller is a message switch. It does not create a direct Alice-to-Bob socket. Both agents independently poll the same public gateway, and the controller places Alice's binary message in Bob's mailbox.

This pattern can later carry MatrixFlow compute tasks, tensors, model shards and control messages. The current prototype carries opaque user messages only.

## Binary frame

MFC1 is deliberately separate from the compute gateway's existing MFR1 task frame.

    +----------+----------------------+-------------------+
    | MFC1     | 4-byte header length | JSON metadata     |
    +----------+----------------------+-------------------+
    | raw binary payload (unchanged)                     |
    +----------------------------------------------------+

The metadata includes protocol version, message ID, sender, recipient, per-recipient sequence number, content type, payload length and SHA-256 digest. The payload remains binary; it is not converted to Base64.

## Message lifecycle

1. Each user agent connects outbound and authenticates with its own token.
2. The sender submits a binary frame to /v1/send-binary.
3. The controller verifies the authenticated sender, recipient ACL, length and checksum.
4. The controller assigns a sequence number and queues the frame for the recipient.
5. The recipient agent long-polls /v1/poll-binary over its outbound connection.
6. The controller returns the same in-flight frame until the recipient acknowledges its message ID.
7. The recipient sends /v1/ack; only then is the next message delivered.

This is at-least-once delivery. Agents should treat message IDs as idempotency keys and avoid applying a non-idempotent action twice. This prototype stores mailboxes in memory; queued messages do not survive controller restart.

## Security boundaries

- The controller prototype binds to loopback only. Expose it through a TLS tunnel or TLS-terminating reverse proxy; do not publish its plain HTTP listener directly.
- Each configured user has a unique token of at least 24 characters.
- Each user has an explicit allowed-recipient list.
- User identity comes from the authenticated token, not from a sender name supplied in a message.
- The controller supports only bounded message forwarding. It has no shell, arbitrary proxy, file-system access or remote code execution endpoint.
- Payload size is capped at 256 KiB by default; each recipient queue is bounded.
- Message content, authorization headers and request paths are not written to access logs.
- SHA-256 detects accidental corruption; it is not end-to-end encryption or a digital signature. The HTTPS tunnel protects the client-to-controller hop. A production user-to-user service should add end-to-end authenticated encryption so the relay cannot read message content.
- Credentials belong in a private local config file or secrets manager; never commit real tokens.

## Local test

From this directory:

~~~bash
python -m unittest -v test_network_controller.py
~~~

The tests run two authenticated users against a local controller and verify:
- 16 KiB binary message from Alice to Bob with exact bytes and SHA-256.
- Delivery retries the same frame until an acknowledgement arrives.
- Duplicate send is idempotent.
- ACLs reject unapproved recipients.
- A sender cannot spoof another user's identity.
- Invalid checksums and unauthenticated requests are rejected.
- Recipient queue limits are enforced.
- The actual client agent can send, receive and acknowledge through the HTTP API.

## Run two local users

Create a private users.json file in this directory (do not commit it):

~~~json
{
  "users": {
    "alice": {
      "token": "REPLACE_WITH_A_LONG_RANDOM_TOKEN_FOR_ALICE",
      "allow": ["bob"]
    },
    "bob": {
      "token": "REPLACE_WITH_A_DIFFERENT_LONG_RANDOM_TOKEN_FOR_BOB",
      "allow": ["alice"]
    }
  },
  "limits": {
    "max_payload_bytes": 262144,
    "max_queue_depth": 32,
    "presence_ttl_seconds": 60
  }
}
~~~

Start the controller:

~~~bash
python controller.py --config users.json --host 127.0.0.1 --port 8767
~~~

In a second terminal, start Bob's listener:

~~~bash
MFC_TOKEN="BOB_TOKEN" python agent.py --url http://127.0.0.1:8767 --user-id bob --listen
~~~

Send a message from Alice:

~~~bash
MFC_TOKEN="ALICE_TOKEN" python agent.py --url http://127.0.0.1:8767 --user-id alice --send-to bob --text "Hello from MatrixFlow"
~~~

For machines on different networks, deploy the controller on a persistent host with a stable HTTPS endpoint, or expose its loopback listener through a named tunnel. Both users run the agent with that HTTPS URL. GitHub Actions Quick Tunnels are temporary test endpoints, not a permanent service address.


## Verified eight-worker bidirectional worker mesh

The eight-worker MFC1 relay experiment is now validated end to end:

[GitHub Actions run #51804739203](https://github.com/pirateal/MatrixFlow/actions/runs/51804739203)

The dedicated workflow is `.github/workflows/matrixflow-eight-worker-mesh.yml`. It starts one loopback-only controller on Worker 0, exposes it through a temporary Cloudflare HTTPS tunnel, then starts seven additional GitHub-hosted worker environments. Each job requests a distinct GitHub OIDC audience (`mfc-user-worker-0` through `mfc-user-worker-7`). The controller derives identity from the verified token and applies an explicit allow-list permitting each worker to message the other seven. Worker 0 alone is allowed to read the aggregate cluster report.

Each agent sent seven unique 1 KiB binary MFC1 messages and received, verified and acknowledged seven messages from its peers. The controller's final aggregate report recorded:

| Acceptance check | Result |
|---|---:|
| Authenticated worker identities | 8 |
| Directed messages queued | 56 |
| Messages delivered | 56 |
| Message acknowledgements | 56 |
| Workers online when report was captured | 8 |
| Worker-to-peer directions exercised | 56 of 56 |

Every worker job completed successfully, as did the gateway and cleanup jobs. The report artifact is named `mfrc-eight-worker-mesh-51804739203`.

**Topology distinction:** this is a logical full mesh implemented over a physical hub-and-spoke relay. Every worker can address every other worker in both directions, but none of the cloud machines accepts a direct inbound peer socket. Each agent makes outbound HTTPS requests to the controller; the controller queues messages in the recipient's mailbox, and the recipient long-polls and acknowledges them. It proves bidirectional application messaging, not direct IP routing between worker VMs.

The transport currently provides at-least-once delivery and in-memory queues. The controller can read the message payloads, so the experiment does not yet provide end-to-end encryption or persistence across controller restarts. The temporary GitHub-hosted workers and Quick Tunnel are test infrastructure, not a permanent cluster service.


## Current limitations and next steps

This is a simple user-message relay, not yet a general virtual network or direct peer-to-peer IP transport. It has no durable database, offline expiry policy, group conversations, end-to-end cryptography, attachments above the frame limit, or user discovery/invitation flow.

Completed communication milestones:
1. Local two-user protocol, binary-integrity and acknowledgement tests.
2. Two-runner outbound-only NAT relay test.
3. Eight-worker authenticated all-to-all MFC1 message exchange: 56 directed deliveries and 56 acknowledgements.

Next milestones:
1. Add durable queue storage, delivery expiry and reconnect handling.
2. Add end-to-end encrypted envelopes and key exchange.
3. Add user/worker discovery and ACL management.
4. Reuse the authenticated routing core for MatrixFlow compute tasks, tensor shards and worker control messages.
5. Compare relay latency/throughput with a persistent relay and investigate direct QUIC/WebRTC data paths where NAT permits.

**Acceptance for milestone 2:** two independent network environments, each initiating only outbound HTTPS, exchange a 16 KiB binary payload through the controller, validate the exact SHA-256 digest, and acknowledge delivery.


## Verified two-runner user-to-user relay

[Workflow run #51804381481](https://github.com/pirateal/MatrixFlow/actions/runs/51804381481) passed with three independent GitHub-hosted runners:

- The gateway runner hosted the controller on loopback and exposed it through a temporary Cloudflare HTTPS tunnel.
- Alice ran on a second runner and submitted a 16 KiB binary payload to Bob.
- Bob ran on a third runner, received the frame over his own outbound HTTPS poll, checked the complete payload and SHA-256 digest, and acknowledged it.

Recorded acceptance markers:

| Check | Result |
|---|---|
| Gateway public URL discovery | PASS |
| Alice OIDC audience authentication | PASS |
| Bob OIDC audience authentication | PASS |
| Alice message queued | PASS |
| Bob received 16,384 bytes | PASS |
| Exact byte-for-byte comparison | PASS |
| SHA-256 comparison | PASS |
| Recipient acknowledgement | PASS |
| Temporary gateway shutdown | PASS |
| Rendezvous cleanup | PASS |

Verified payload SHA-256:

`7d703dafa555ad940cce58b9854f468b1217b4ff3410808e355b273dd891b48e`

The rendezvous issue contained only the temporary tunnel URL and readiness/completion markers. It did not contain either user's OIDC credential. The controller verified each token against a different audience (`mfc-user-alice` and `mfc-user-bob`) and checked the repository, branch, workflow reference and run ID.

A separate concurrent attempt, [run #51804430917](https://github.com/pirateal/MatrixFlow/actions/runs/51804430917), failed on Bob's first HTTPS connection with `OSError: [Errno 101] Network is unreachable`; the runner had selected an unusable IPv6 route. The client was then changed to use IPv4 explicitly, matching the previously tested MatrixFlow worker transport. The IPv4-hardened repeat is [run #51804543218](https://github.com/pirateal/MatrixFlow/actions/runs/51804543218).

This is now proof of application-level user-to-user communication through a MatrixFlow relay controller, not direct peer-to-peer sockets. Both users initiated outbound connections; the controller routed the message between their mailboxes.



## Verified concurrent cross-runner TCP streams over MVTCP

The Linux TUN overlay carries real TCP sockets between separate GitHub-hosted Linux runners. This is a real TCP/IP data path, not merely application messages or synthetic packet frames.

Two successive stress levels passed:

- [Four-concurrent-TCP-stream run #51893650759](https://github.com/pirateal/MatrixFlow/actions/runs/51893650759)
- [Eight-concurrent-TCP-stream run #51893847116](https://github.com/pirateal/MatrixFlow/actions/runs/51893847116)

Each client opens independent TCP sockets concurrently. Every connection sends 16,384 bytes, half-closes its sending side, receives the complete echoed stream, and verifies exact byte equality and SHA-256.

| Acceptance check | Four-flow run | Eight-flow run |
|---|---:|---:|
| Concurrent TCP connections | 4 | 8 |
| Alice → Bob application payload | 65,536 bytes | 131,072 bytes |
| Bob → Alice application payload | 65,536 bytes | 131,072 bytes |
| Per-flow payload each direction | 16,384 bytes | 16,384 bytes |
| SHA-256 per flow | Match | Match |
| TCP handshake and FIN/half-close | PASS | PASS |
| Linux TUN packet forwarding | PASS | PASS |
| Authenticated MFC1 relay delivery | PASS | PASS |
| Alice, Bob, gateway and cleanup | PASS | PASS |

Payload digest for every flow:

`a1f259d4365ed4320c377ce26f5c8c56dcdc9a89e7b641bfd8eabfbbeac86654`

In the eight-flow run, Bob's TUN transmit counter recorded 136,064 bytes of TCP payload transmissions for 131,072 application bytes in the return direction. This includes additional TCP retransmission traffic; Alice's TCP stack reassembled the streams and the application verified all 131,072 bytes exactly. This demonstrates that TCP sequencing and retransmission behavior operate over the MVTCP packet path, but it is not yet a controlled packet-loss benchmark.

**What this proves:** separate Linux network namespaces on separate GitHub-hosted VMs can establish eight simultaneous IPv4 TCP connections over the authenticated outbound-only MatrixFlow relay, exchange 256 KiB of application payload in total, and verify every stream byte-for-byte.

**What it does not yet prove:** production-grade performance, long-duration stability, recovery after relay restart, controlled packet-loss behavior, IPv6, Windows TUN integration, or unrestricted internet egress. The current transport is still the MFC1 HTTPS polling/mailbox relay, not a direct peer socket or a persistent high-throughput data channel.

Next engineering steps:
1. Repeat with longer streams and higher concurrent connection counts.
2. Add controlled loss, delay, reordering and relay restart tests; record throughput, latency and retransmissions.
3. Implement a restricted third-node egress gateway with explicit destination/port ACLs and NAT; keep default-deny and do not expose an open proxy.
4. Evaluate a persistent TLS data channel (then QUIC where outbound UDP is available) to reduce per-packet HTTPS polling overhead.


### Verified TCP retransmission after deliberate packet loss

[Run #51894304110](https://github.com/pirateal/MatrixFlow/actions/runs/51894304110) deliberately discarded the first 1,024-byte TCP data segment received by Bob. Bob then observed Alice's Linux TCP stack retransmit the same sequence number. The eight concurrent TCP streams completed and all per-flow byte comparisons and SHA-256 checks passed on both endpoints.

Recorded sequence number: `1279254351`. Markers: `MVTCP_TCP_FAULT_DROP_FIRST_DATA`, `MVTCP_TCP_RETRANSMISSION_OBSERVED`, and `MVTCP_TCP_LOSS_RECOVERY_PASS`.

Scope: one controlled dropped data segment in each direction. Random loss, packet reordering, congestion and relay-restart recovery remain untested.

A stronger bidirectional fault-injection run also passed: [run #51894556270](https://github.com/pirateal/MatrixFlow/actions/runs/51894556270). Both Alice and Bob independently discarded their first inbound TCP data segment, observed retransmission of the same TCP sequence number, and completed all eight streams. All 16 application-side per-flow SHA-256 checks matched. This verifies single-segment loss recovery in both directions for this test configuration; it is not a random-loss or sustained-loss benchmark.

### HTTP/1.1 keep-alive

The MFC1 controller now supports HTTP/1.1 persistent connections, and a local integration test confirms that an agent reuses the same HTTPS socket across connect/status/poll requests. [CI run #51897675331](https://github.com/pirateal/MatrixFlow/actions/runs/51897675331) passed all 29 tests. The cross-runner TCP test also passed with keep-alive enabled ([#51897686928](https://github.com/pirateal/MatrixFlow/actions/runs/51897686928)). Its measured throughput was 0.037 MiB/s at Alice and 0.035 MiB/s at Bob, below the previous batch-only run's 0.049/0.045 MiB/s; no speed improvement is claimed until repeated controlled runs confirm one.

### Verified MVT1 packet batching

The live MVTCP worker now batches up to 32 MVT1 IP packets into a bounded MVB1 frame (128 KiB maximum) and sends one authenticated MFC1 relay message for the batch. The receiver validates each packet and ACKs the batch.

- [TCP batching run #51897383192](https://github.com/pirateal/MatrixFlow/actions/runs/51897383192): eight concurrent 64 KiB streams per direction, byte/hash checks and same-flow reordering all passed.
- [UDP batching run #51897383168](https://github.com/pirateal/MatrixFlow/actions/runs/51897383168): real TUN UDP request/reply passed.
- [Codec/unit tests #51897427300](https://github.com/pirateal/MatrixFlow/actions/runs/51897427300): 16 tests passed.

For the same 8 × 64 KiB TCP workload, application throughput increased from approximately 0.004 MiB/s before batching to 0.049 MiB/s at Alice and 0.045 MiB/s at Bob after batching—roughly an 11–12× improvement in this hosted-runner test. This is an observed prototype result, not a production benchmark.

### Verified larger concurrent TCP transfer and throughput baseline

[Run #51896747092](https://github.com/pirateal/MatrixFlow/actions/runs/51896747092) passed with eight simultaneous connections carrying 64 KiB per connection in both directions: 512 KiB Alice-to-Bob and 512 KiB Bob-to-Alice. All eight SHA-256 comparisons passed, and the same-flow reordering test passed at both endpoints.

Measured application throughput was approximately 0.004 MiB/s per direction over the current HTTPS polling/mailbox relay (Alice: 139.394 seconds; Bob: 140.740 seconds). This is a deliberately recorded baseline, not a performance claim. It identifies per-packet HTTPS relay overhead as the next major optimization target.

### Verified same-flow TCP packet reordering

[Run #51896134017](https://github.com/pirateal/MatrixFlow/actions/runs/51896134017) deliberately delivered the second TCP data segment before the first at both TUN receive endpoints. The corrected test binds both packets to the same IPv4/TCP 4-tuple and requires the `same_flow=true` marker. Both endpoints passed, all eight 16 KiB streams completed, and every SHA-256 digest matched. An earlier run (#51895487480) was excluded because its first implementation could compare packets from different TCP connections; the corrected test avoids that false positive.


## Latest MFC1 receive-path optimisation

The MVTCP receiver now sends the previous message acknowledgement as part of its next long-poll request. The controller applies the ACK before waiting for another message, eliminating a separate HTTPS request per received batch. The worker still explicitly acknowledges its final pending message on shutdown.

Verification:
- [MFC1 self-test #51897992238](https://github.com/pirateal/MatrixFlow/actions/runs/51897992238): 30 tests passed, including combined ACK/next-poll, real agent exchange and two-user binary delivery.
- [Cross-runner TCP #51897992186](https://github.com/pirateal/MatrixFlow/actions/runs/51897992186): eight concurrent 64 KiB streams passed in both directions; SHA-256 checks and same-flow reordering passed at Alice and Bob; gateway and cleanup passed.

This reduces request/round-trip overhead per batch. It is not yet claimed as a throughput gain: this run measured 0.035 MiB/s at Alice and 0.031 MiB/s at Bob, and repeatable benchmarking is still needed.


## Larger eight-flow TCP transfer verified

[Run #51898321420](https://github.com/pirateal/MatrixFlow/actions/runs/51898321420) passed with eight simultaneous TCP connections carrying 256 KiB per connection in each direction: 2 MiB Alice-to-Bob and 2 MiB Bob-to-Alice. All eight SHA-256 checks matched, same-flow packet reordering passed at both endpoints, all response bytes drained, and gateway/cleanup succeeded. Measured rates were 0.050 MiB/s at Alice and 0.057 MiB/s at Bob. These are prototype hosted-runner measurements, not production performance guarantees.


## 1 MiB-per-flow cross-runner TCP test verified

[Run #51898601363](https://github.com/pirateal/MatrixFlow/actions/runs/51898601363) passed with eight concurrent connections, each carrying 1 MiB in both directions: 8 MiB Alice-to-Bob and 8 MiB Bob-to-Alice. All per-flow SHA-256 checks and same-flow reordering assertions passed; all eight FIN packets drained; gateway and cleanup passed. Measured rates were 0.062 MiB/s at Alice and 0.076 MiB/s at Bob. These are prototype hosted-runner measurements, not production guarantees.


## Controlled TCP delay/jitter test

The TCP workflow now injects 1 ms base delay plus deterministic 0–2 ms jitter on inbound TCP data segments at both TUN endpoints. The 256 KiB-per-flow, eight-connection test passed ([#51899986441](https://github.com/pirateal/MatrixFlow/actions/runs/51899986441)): 2 MiB transferred each way, all eight hashes and reorder assertions passed, and all response FIN packets drained. Alice measured 0.015 MiB/s; Bob measured 0.019 MiB/s.

The 1 MiB-per-flow attempt with the same impairment timed out ([#51899337994](https://github.com/pirateal/MatrixFlow/actions/runs/51899337994)); it is explicitly not accepted as a pass. The current delay injector sleeps inside the relay receive thread and therefore creates head-of-line blocking. This test demonstrates bounded-delay correctness for the smaller workload, not a realistic WAN jitter model.


## Non-blocking packet-delay scheduler verified

The delay test now uses a bounded due-time queue and a separate TUN delivery thread, so the relay receive loop can continue polling while delayed packets wait. Shutdown drains the queue after the receiver exits. The queue limit is 4,096 packets.

[Run #51900544871](https://github.com/pirateal/MatrixFlow/actions/runs/51900544871) passed eight concurrent 256 KiB TCP streams with 1 ms base delay plus 0–2 ms deterministic jitter at both ends. All eight hashes and same-flow reorder assertions passed; all scheduled packets were delivered; response drain and cleanup passed. Measured rates were 0.051 MiB/s at Alice and 0.056 MiB/s at Bob. This is a prototype test result, not a production/WAN performance claim.


## 1 MiB TCP streams pass with scheduled delay/jitter

[Run #51900822529](https://github.com/pirateal/MatrixFlow/actions/runs/51900822529) passed eight concurrent 1 MiB TCP streams in both directions with 1 ms base delay plus 0–2 ms deterministic jitter at both endpoints. All hashes, reorder assertions, delayed-packet delivery counts, response drain and cleanup passed. Alice measured 0.049 MiB/s and Bob 0.057 MiB/s. The earlier blocking-delay timeout remains documented in the engineering test log.


## Durable compute task queue (separate from MFC1 message mailboxes)

The controller also has an optional **SQLite-backed compute queue**. This is distinct from the MFC1 peer-message mailboxes described above: MFC1 user messages are currently held in the controller's process memory, while compute tasks can be stored in a file-backed SQLite database.

When enabled in the private controller config, the compute queue provides:

- Binary task payloads with SHA-256 recorded at enqueue time.
- Atomic FIFO task claims across independent worker processes.
- Lease tokens that fence stale workers from heartbeating or completing reclaimed work.
- Worker heartbeats, lease-expiry recovery, bounded retries and terminal failure state.
- Binary results with SHA-256, idempotent duplicate completion and task-status counters.
- SQLite WAL journaling and `synchronous=FULL`; the database is file-backed, not `:memory:`.

The HTTP task API is:

| Operation | Endpoint | Access |
|---|---|---|
| Submit binary task | `POST /v1/tasks` | Controller admin |
| Claim task | `POST /v1/tasks/claim` | Configured worker |
| Extend a lease | `POST /v1/tasks/heartbeat` | Current lease owner |
| Commit binary result | `POST /v1/tasks/complete` | Current lease owner |
| Return task for retry / fail | `POST /v1/tasks/fail` | Current lease owner |
| Inspect task / queue stats | `GET /v1/tasks/{id}`, `GET /v1/tasks/stats` | Controller admin |
| Retrieve completed result | `GET /v1/tasks/result/{id}` | Controller admin |

A minimal optional config block looks like this (use actual configured worker identities and keep the enclosing user/OIDC config private):

```json
{
  "compute": {
    "enabled": true,
    "database_path": "state/tasks.sqlite3",
    "max_payload_bytes": 4194304,
    "workers": ["worker-0", "worker-1", "worker-2", "worker-3",
                "worker-4", "worker-5", "worker-6", "worker-7"]
  }
}
```

The database survives a controller process restart **only when the same database file and storage volume are retained**. A SQLite file on a GitHub-hosted runner survives a controller process restart during that job, but it is lost when GitHub destroys the runner VM. For a persistent MatrixFlow service, place the controller and database on a persistent Linux host or attach a durable volume; GitHub-hosted CPUs can still connect as short-lived workers and claim the next available tasks.

Delivery is at-least-once, not exactly-once. Compute handlers must be idempotent by `task_id`; lease fencing prevents an old worker from committing after another worker has reclaimed the task. The existing HTTP integration tests cover task submission, binary payload integrity, worker authorization, heartbeat, result commit, stale lease rejection and disabled-queue compatibility.

The eight-worker stress regression added to `test_durable_task_queue.py` enqueues 64 independent 2 KiB tasks, starts eight concurrent SQLite-backed workers, makes all eight acquire a lease before draining the remaining queue, then reopens the database and validates every result digest. It exercises the queue's concurrency and restart guarantees without requiring an external server.


## Batched INT8 matrix-vector compute across eight CPUs

The separate branch `matrixflow-int8-batch-experiment` introduces task type `matrixflow.int8_matvec_batch.v1`. Each task carries one shared 128×128 signed-INT8 matrix and 64 independent signed-INT8 vectors. The worker reuses the same matrix for all 64 dot products:

- Input payload: 24,582 bytes; output payload: 65,540 bytes.
- Work per task: 64 × 128 × 128 = 1,048,576 multiply-accumulates.
- Eight dedicated first-wave tasks guarantee participation by all eight runners; 56 tasks follow in the shared CPU queue.
- Whole run: 64 tasks, 4,096 vectors and 67,108,864 multiply-accumulates.
- Native C calls the runtime-dispatched AVX2/portable INT8 kernel for each vector. Each runner benchmarks its batch locally before claiming queue tasks.
- The controller verifies all 4,096 returned output vectors against a Python INT64 reference and checks each stored SHA-256 digest.

The compute payload cap is 128 KiB so the 65,540-byte result fits. The SQLite database remains on the temporary gateway runner for this experiment; this tests distributed compute and task batching, not permanent hosting.
