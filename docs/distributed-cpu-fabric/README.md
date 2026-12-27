# MatrixFlow Distributed CPU Fabric

## Current verified result

MatrixFlow has a working multi-runner TCP task fabric using a temporary reverse TCP tunnel. The runners are separate GitHub-hosted Linux machines. They establish outbound connections; the coordinator exposes its local TCP service through Pinggy's raw TCP tunnel. GitHub Actions artifacts are used only to distribute the temporary endpoint. The actual task and result payloads travel over TCP.

No VPN or Tailscale is used.

## Verified experiments

| Experiment | Result | Run |
|---|---|---|
| Two-runner raw TCP round-trip | PASS; 260-byte request and 72-byte SHA-256 acknowledgement | https://github.com/pirateal/MatrixFlow/actions/runs/51957090894 |
| Three-runner hub | PASS; coordinator plus two concurrent TCP clients | https://github.com/pirateal/MatrixFlow/actions/runs/51957176100 |
| Eight-worker raw TCP fabric | PASS; eight independent clients, 256 FP4 nodes each, bidirectional transform and verification | https://github.com/pirateal/MatrixFlow/actions/runs/51957272549 |
| Eight-worker distributed compute | PASS; coordinator dispatched tasks, workers computed locally, coordinator independently verified results | https://github.com/pirateal/MatrixFlow/actions/runs/51957398415 |
| Sixteen-worker large-tile stress | PASS; 16 workers, 65,536 FP4 nodes each, 1,048,576 nodes total | https://github.com/pirateal/MatrixFlow/actions/runs/51957512166 |

## Sixteen-worker task protocol

The current protocol is a simple binary request/response exchange.

1. Worker opens an outbound TCP connection to the coordinator's public tunnel endpoint.
2. Worker sends `MF4H` plus its one-byte worker ID.
3. Coordinator sends `MF4Q`, the worker ID, and 65,536 FP4 values packed as two 4-bit values per byte.
4. Worker computes locally:

   `y[i] = (x[i] * x[i] + 3 * x[i] + worker_id) mod 16`

5. Worker returns `MF4R`, the worker ID, and the packed result.
6. Coordinator independently recomputes the expected output and verifies every node.

For the 16-worker test:
- FP4 nodes per task: 65,536
- Packed input or output: 32,768 bytes
- Total nodes: 1,048,576
- Coordinator measured window: 20.477 seconds from first accepted connection through final verification.

This is a correctness and communication milestone, not a speedup claim. A proper performance comparison still needs serial baselines, repeated trials, payload throughput, latency distributions, and CPU utilization.

## Network topology

Current topology is hub-and-spoke:

```text
Worker 01 ─┐
Worker 02 ─┤
Worker 03 ─┤
    ...    ├── outbound TCP tunnels ── public TCP relay ── Coordinator
Worker 15 ─┤
Worker 16 ─┘
```

The public relay receives the workers' TCP connections and forwards their byte streams through the coordinator's outbound SSH tunnel. This proves raw TCP communication through a reverse relay. It does not prove direct peer-to-peer TCP without a relay.

The free Pinggy tunnel is temporary (advertised 60-minute lifetime) and its host/port changes on reconnect. It is suitable for experiments, not a persistent production endpoint. See https://pinggy.io/docs/tcp_tunnels/.

## Next engineering steps

1. Move the packet framing, exact-read helpers, FP4 nibble packing, checksums, and retry logic into a reusable MatrixFlow transport module.
2. Add a persistent connection pool so each worker can process multiple tasks without reconnecting.
3. Add task IDs, sequence numbers, payload lengths, checksums, timeouts, heartbeats, and reconnect/retry handling.
4. Add a coordinator scheduler with work queues, worker capability discovery, and deterministic result aggregation.
5. Benchmark 1, 2, 4, 8, and 16 workers against a serial CPU baseline; measure useful operations per second, throughput, latency, and communication overhead.
6. Test larger tiles and real matrix-vector or tensor workloads, then compare the same protocol with local CPU and CUDA execution.
7. Investigate direct IPv6 or simultaneous-open connectivity separately; keep the relay path as a reliable fallback.

## Operational notes

- The workflows live under `.github/workflows/` on branch `matrixflow-two-runner-fabric-v2`.
- The current free relay endpoint is ephemeral and should never be hardcoded.
- GitHub artifacts carry only the endpoint metadata; the task payloads use TCP.
- Never treat a green workflow as proof of TCP success unless the logs contain the worker and coordinator verification markers.


## Persistent bidirectional sessions

Run 51957756518 verified eight persistent TCP sessions. Each worker kept one connection open for 16 request/response rounds. Every round carried a worker heartbeat, a coordinator-to-worker task, a worker-to-coordinator computed result, and a coordinator-to-worker checksum acknowledgement.

- Workers: 8
- Rounds per worker: 16
- Total verified rounds: 128
- FP4 nodes computed: 524,288
- Coordinator errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51957756518

## Peer-to-peer messaging through the TCP hub

Run 51957893116 verified a ring of eight independent runners exchanging messages with each other through the coordinator. Each peer sent a 32-byte message to its next peer; the recipient checked the payload and returned a SHA-256 acknowledgement to the sender. The broker forwarded both messages and acknowledgements over the peers' persistent TCP connections.

- Peers connected: 8
- Peer messages relayed: 8
- Peer acknowledgements relayed: 8
- Peers completed: 8
- Errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51957893116

This is application-level peer-to-peer messaging through a hub, not direct socket connections between worker machines. It proves that any connected worker can address another worker and receive a verified reply without the workers needing inbound public ports. The coordinator is currently the message relay and rendezvous point.


## Eight-peer all-to-all messaging

Run 51958187875 verified a complete directed message exchange among eight runners over persistent TCP sessions through the broker. Every peer sent one 256-byte payload to each of the other seven peers, received and validated seven incoming messages, and received seven SHA-256 acknowledgements for its outgoing messages.

- Peers: 8
- Directed peer messages: 56
- Verified acknowledgements: 56
- Each peer: 7 sent, 7 received, 7 acknowledgements
- Errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51958187875

This is a full logical all-to-all communication mesh implemented by a TCP hub. Every peer can address every other peer, while only needing an outbound connection. The hub forwards payloads and acknowledgements. The worker machines do not yet have direct peer-to-peer sockets; the hub remains the network relay.


## Sustained all-to-all traffic test

Run 51958375469 extended the eight-peer full mesh to 32 message rounds per destination. Each runner sent 32 distinct 256-byte messages to each of the other seven runners over one persistent TCP connection, received 224 messages, validated each payload, and returned 224 SHA-256 acknowledgements.

- Peers: 8
- Directed messages: 1,792
- Verified acknowledgements: 1,792
- Payload data forwarded: 458,752 bytes, excluding protocol headers and acknowledgements
- Each peer: 224 sent, 224 received, 224 acknowledgements verified
- Errors: 0
- Individual peer session times in this run: approximately 4.7–6.3 seconds for most peers; one queued worker had a shorter measured active session.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51958375469

The hub now passes both a one-shot all-to-all exchange and a sustained multi-frame exchange. This is a more meaningful communication test than simply opening sockets: it validates repeated routing, message framing, per-message integrity, acknowledgements, and persistent connections.


## TCP reconnect and task recovery

Run 51958554735 deliberately dropped worker 2's TCP connection after it had completed and acknowledged round 2. The worker then opened a new outbound TCP connection and supplied its last completed round. The coordinator verified that offset and resumed at round 3, without replaying or skipping completed work.

- Workers: 4
- Tasks completed: 64 of 64
- FP4 nodes: 262,144
- Connections: 5 (four initial sessions plus one reconnect)
- Forced disconnects: 1
- Successful resumptions: 1
- Coordinator errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51958554735

This validates application-level reconnect and exact task resumption. It is not transparent TCP session migration: the worker reconnects and resumes from a verified application checkpoint.


## Direct IPv6 reachability probe

Run 51958725916 checked whether a GitHub-hosted runner had a public IPv6 address suitable for a direct inbound TCP listener. Peer A could not establish IPv6 egress to the public address-discovery endpoint, so the direct IPv6 test was skipped. This environment currently offers no usable public IPv6 path through this probe.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51958725916

This does not change the working reverse-TCP relay design. Direct peer TCP remains unproven; the verified option is outbound TCP from each peer to the public relay.


## Reusable framed transport prototype

Added `experiments/distributed_tcp_fabric/mf_tcp_protocol.py` as a standalone experimental helper (not a package dependency). It provides:
- Versioned, length-prefixed MatrixFlow frames.
- Peer ID, sequence number, flags, and frame type.
- SHA-256 payload integrity checking.
- Exact-read handling for fragmented TCP streams.
- Maximum payload enforcement.
- FP4 high-nibble/low-nibble packing with odd-length padding validation.

Nine unit tests pass, including fragmented stream delivery, checksum corruption, truncated frames, oversized frames, and FP4 packing.

CI run: https://github.com/pirateal/MatrixFlow/actions/runs/51958865808

## Framed TCP four-worker compute integration

Run 51960082580 is the first complete multi-runner integration using the reusable `mf_tcp_protocol.py` framing module. Four independent GitHub-hosted workers each maintained one TCP connection to the coordinator through the temporary reverse TCP relay. The coordinator sent eight FP4 tasks to every worker; each worker returned its transformed lattice and verified the coordinator's SHA-256 acknowledgement.

- Workers: 4
- Tasks per worker: 8
- Total verified tasks: 32
- FP4 nodes per task: 8,192
- Total FP4 nodes processed: 262,144
- Heartbeats: 32
- Worker sessions: 4 persistent sessions
- Coordinator errors: 0
- Worker jobs: 4 of 4 passed
- Coordinator job: passed

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51960082580

The initial endpoint handoff implementation queried artifact metadata and downloaded the archive URL directly. A subsequent integration exposed intermittent HTTP 404 responses even after the upload step had completed. The follow-up reliability test below replaces that custom download path with GitHub's official actions/download-artifact@v4 action and staged retries.

This test proves a complete framed TCP compute round trip across four separate runners. The topology remains worker-to-coordinator through a temporary public TCP relay. It does not claim direct peer sockets. The separate eight-peer all-to-all tests prove application-level peer addressing through a hub; the next step is to combine peer-originated FP4 work/result routing with the reusable framed protocol.


## Framed TCP four-worker integration: endpoint retry verified

Run 51960563688 is the successful re-test after replacing the custom artifact ZIP download with GitHub's official actions/download-artifact@v4. Workers make up to four download attempts with increasing delays. This accommodates the short interval between worker startup and the coordinator finalizing the endpoint artifact.

Coordinator log summary:
- Workers connected: 4 of 4
- Workers completed: 4 of 4
- Tasks completed: 32
- FP4 nodes processed: 262,144
- Heartbeats validated: 32
- Coordinator errors: 0
- Coordinator result: MF_FRAMED_TCP_INTEGRATION_PASS

Each worker independently logged MF_FRAMED_WORKER_PASS after eight tasks and 65,536 FP4 nodes. Measured worker session times were approximately 1.08–1.22 seconds; these are task-session measurements, not an end-to-end throughput benchmark.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51960563688

The endpoint artifact is only rendezvous metadata. MatrixFlow frame messages, packed FP4 task data, heartbeat frames, results, and SHA-256 acknowledgements travel over the persistent TCP sessions through the temporary Pinggy reverse TCP tunnel. No Tailscale or VPN is used.

This closes the four-worker framed TCP compute integration milestone. Combined with the earlier eight-peer all-to-all hub tests, we have separately verified (1) each peer can address every other peer through the hub and receive integrity-checked acknowledgements, and (2) the framed FP4 task/result protocol works across four independent runners. The two capabilities are not yet unified into a peer-originated FP4 task scheduler: the next step is to allow one worker to submit work addressed to another worker, have the hub route it, and return the computed result to the original sender. Direct peer sockets remain unproven; the verified path is hub-and-spoke TCP through an ephemeral public relay.

## Eight-worker framed all-to-all FP4 compute mesh

Run 51960807193 scales the framed peer-originated compute exchange from four to eight independent workers. Each worker maintained one persistent outbound TCP connection through the broker and sent four FP4 tasks to each of the other seven workers. Every recipient computed the result and returned it to the origin. The coordinator independently recomputed and validated every result before forwarding it.

- Workers: 8
- Directed peer relationships: 56 (each worker addressed 7 others)
- Tasks per directed relationship: 4
- Total FP4 tasks: 224
- Tasks sent by each worker: 28
- Tasks received and computed by each worker: 28
- Results verified by each worker: 28
- FP4 nodes per task: 4,096
- Total FP4 nodes processed: 917,504
- Coordinator pending tasks at completion: 0
- Coordinator errors: 0
- Worker jobs: 8 of 8 passed
- Coordinator job: passed

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51960807193

This is an eight-node logical all-to-all compute fabric using the versioned MatrixFlow frame protocol, framed peer-originated task messages, FP4 payloads, destination-side computation, result routing, SHA-256 frame integrity, and independent origin/coordinator correctness checks. As with the previous tests, the topology is relayed through a coordinator and temporary public TCP tunnel. It is not direct peer-to-peer sockets or a persistent public service.

### Current verified capability

The current experimental fabric demonstrates:
1. Every connected worker can originate FP4 work for every other worker.
2. Every worker can accept work from every other worker.
3. The destination computes the task and returns its result over the same persistent session.
4. The origin verifies the returned result; the coordinator independently verifies the result too.
5. Completion is exact: the test checks the expected task count and zero pending results before passing.

The next reliability milestone is a shared task scheduler with worker heartbeats, worker-loss detection, and automatic reassignment of tasks that have not yet been acknowledged.

## Shared task scheduler with worker-loss recovery

Run 51961188046 verified a broker-managed task queue using persistent framed TCP worker sessions. Four workers requested work with heartbeat frames. The coordinator issued FP4 tasks, independently validated every returned result, and acknowledged results with SHA-256 digests.

The test deliberately disconnected worker 2 while it held task 0, before the worker returned any result. The coordinator detected EOF, cleared the worker's lease, and requeued task 0. Worker 3 then received it as attempt 2 and returned the correct result.

- Workers connected: 4
- Workers completing normally: 3
- Deliberately disconnected workers: 1
- FP4 tasks completed: 32 of 32
- Results independently verified: 32
- FP4 nodes processed: 65,536 (2,048 per task)
- Task 0 attempts: 2 (worker 2, then worker 3)
- Automatic reassignments: 1
- Heartbeat / work-poll frames: 37
- Pending tasks at completion: 0
- Queued tasks at completion: 0
- Coordinator errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51961188046

This proves basic lease-loss detection and automatic reassignment for an uncompleted task. It does not yet cover worker failure after a result is committed but before its acknowledgement reaches the worker, durable scheduler state across coordinator restarts, or duplicate-result suppression across retries. Those are the next recovery cases to test.


## Framed all-to-all peer FP4 compute

Run 51961192488 is the first successful integration of peer-originated FP4 work with the reusable MatrixFlow framed TCP transport. Each of four logical peers submitted one task to each of the other three peers. The hub routed PEER_DATA frames to the destination peer and routed PEER_ACK result frames back to the original sender. Each source independently checked task identity, result size, SHA-256 digest, and the expected FP4 transform.

Coordinator summary:
- Logical peers connected: 4 of 4
- Peer tasks routed: 12 of 12 (every ordered source/destination pair)
- Peer FP4 nodes computed: 12,288 (1,024 per directed task)
- Peer result acknowledgements routed: 12 of 12
- Coordinator-to-worker tasks: 32, covering 262,144 FP4 nodes
- Worker heartbeats: 32
- Workers completed: 4 of 4
- Coordinator errors: 0
- Final marker: MF_FRAMED_TCP_PEER_COMPUTE_PASS

Every peer logged three peer tasks sent, three peer tasks computed, and three peer results validated. The topology in this run used worker 1 as a local worker process on the coordinator runner plus workers 2, 3, and 4 on separate GitHub-hosted runners. This fits the hosted-runner concurrency limit while still testing four peer identities and the complete directed all-to-all compute route.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51961192488

This is the first verified demonstration that every peer can submit FP4 work to every other peer and receive a verified computation result through the MatrixFlow TCP hub. The worker peers still do not open direct sockets to one another: the coordinator routes all requests and replies over the persistent worker connections using the temporary reverse TCP relay. The next engineering step is a dynamic task queue with heartbeats, worker-loss detection, task leases, and reassignment of unfinished work.

## Silent-worker lease timeout and automatic task reassignment

Run 51961463594 extends the previous worker-loss test. Worker 2 received task 0, kept its TCP connection open, and then stopped sending heartbeats or results. This simulates a stalled process rather than a clean disconnect.

A coordinator watchdog applies a 5-second task lease. When the deadline expired, it fenced worker 2, removed the stale lease, requeued task 0, and allowed worker 4 to complete it on attempt 2. The coordinator independently validated the replacement result.

- Workers registered: 4
- Silent worker quarantined: worker 2
- Lease duration: 5 seconds
- Lease expiries: 1
- Tasks completed: 32 of 32
- Results independently verified: 32
- FP4 nodes processed: 65,536
- Reassignments: 1
- Task 0 assignment history: worker 2, then worker 4
- Heartbeat/work-poll frames: 96
- Pending tasks at completion: 0
- Queued tasks at completion: 0
- Coordinator errors: 0

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51961463594

This proves timeout-based detection of a stalled worker whose TCP connection remains open, in addition to the earlier EOF-triggered recovery. A production scheduler still needs lease renewal while long-running work is legitimately active, durable task state across coordinator restarts, and careful exactly-once commit/ack handling when a worker fails after its result has already been accepted.


## Shared task queue and lease recovery

Run 51961853965 passed the complete framed TCP workflow with a shared task queue, per-worker task leases, worker disconnect detection, and automatic reassignment. This stage ran after the coordinator FP4 task round and all-to-all peer-compute stage.

The coordinator queued eight ordinary 1,024-node FP4 tasks (IDs 1000–1007) and a deliberate recovery task (ID 9000). Worker 4 received task 9000 and intentionally closed its TCP connection before returning a heartbeat or result. The coordinator detected EOF while that task was leased, marked worker 4 as lost, returned task 9000 to the shared queue, and assigned it to worker 1. Worker 1 recomputed the task and returned a result that passed the coordinator's numerical and SHA-256 checks.

Verified scheduler totals:
- Scheduler tasks completed: 9 of 9
- FP4 nodes computed by scheduler: 9,216
- Lease attempts: 10 (the recovery task was attempted twice)
- Lost worker connections: 1 (worker ID 4)
- Task reassignments: 1 (task 9000, worker 4 to worker 1)
- Active workers completing the queue: 3 (IDs 1, 2, and 3)
- Remaining queued tasks: 0
- Remaining in-flight leases: 0
- Coordinator errors: 0

The same run also revalidated the earlier stages: four logical peers connected; 32 coordinator FP4 tasks completed across 262,144 nodes; 32 heartbeats were checked; all 12 directed peer tasks (12,288 FP4 nodes) were routed and acknowledged; and all four logical peers completed the peer stage. The final coordinator summary was:

`CONNECTED 4 CORE_WORKERS_DONE 4 WORKERS_DONE 4 TASKS 32 NODES 262144 HEARTBEATS 32 PEER_TASKS 12 PEER_NODES 12288 PEER_ACKS 12 SCHED_TASKS 9 SCHED_NODES 9216 SCHED_ATTEMPTS 10 SCHED_REASSIGNMENTS 1 LOST_WORKERS 1 LOST_WORKER_IDS [4] SCHED_WORKERS_DONE 3 QUEUE_REMAINING 0 INFLIGHT_REMAINING 0 ERRORS 0 LOCAL_WORKER_RC 0`

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51961853965

The workflow uses four logical peer identities, with worker 1 running locally on the coordinator runner and workers 2, 3, and 4 on separate GitHub-hosted runners. The TCP hub and temporary reverse tunnel remain in the data path; direct peer sockets are still not proven. The forced disconnect is an application-level failure/requeue test on a live TCP connection, not a general fault-tolerance proof for every network failure mode.

## TCP protocol unit test update

Run 51961834768 passed all 10 protocol unit tests, including a round-trip test for the TASK_REQUEST frame used by the shared task queue.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51961834768


## Rate-calibrated adaptive FP4 work allocation

Run 51963478964 passed the full framed TCP, all-to-all peer compute, worker-loss recovery, and adaptive workload allocation sequence. After the fixed recovery queue completed, the three surviving workers each processed a 131,072-node calibration tile. The worker timed only its local FP4 transform; network transfer and coordinator overhead were excluded from the measured compute rate.

The coordinator used the observed node rate to choose a bounded tile size targeting approximately one millisecond of local transform work, quantized in 4,096-node units. It then split the remaining 196,608-node adaptive workload in proportion to the three measured rates using largest-remainder allocation, preserving the exact total node count.

Measured peer calibration and assignments in this run:

| Peer | Measured rate | Tile size | Assigned work | Completed tasks |
|---|---:|---:|---:|---:|
| 1 (local worker) | 20.80M nodes/s | 20,480 nodes | 61,440 nodes | 3 |
| 2 (remote runner) | 16.72M nodes/s | 16,384 nodes | 49,152 nodes | 3 |
| 3 (remote runner) | 27.99M nodes/s | 28,672 nodes | 86,016 nodes | 3 |
| **Total** | — | — | **196,608 nodes** | **9** |

Coordinator verification:
- Calibration reports: 3 of 3
- Distinct tile sizes: 3
- Adaptive tasks independently validated: 9
- Adaptive FP4 nodes processed: 196,608 of 196,608
- Per-worker node budgets exactly matched completed nodes
- Queue remaining: 0
- In-flight leases remaining: 0
- Worker-4 disconnect and task-9000 reassignment: passed
- Peer compute: 12 directed tasks and 12 acknowledgements passed
- Coordinator errors: 0
- Final marker: MF_FRAMED_TCP_ADAPTIVE_RECOVERY_PASS

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51963478964

This is a functional scheduler test, not a distributed speedup benchmark. The calibration rate measures the local Python FP4 transform only and is affected by runtime noise and the runner's available CPU share. The allocation rule adapts tile size and total work share to those measured rates; end-to-end throughput still needs repeated trials with network overhead, task latency, and CPU utilisation measured separately.

## Adaptive and transport unit tests

Run 51963483380 passed all 19 unit tests: 10 framed TCP/FP4 transport tests and 9 adaptive scheduler tests covering deterministic transforms, tile bounds, tile-size scaling, rate-proportional budgets, and exact work conservation.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51963483380

## Native C TCP transport fast path

Run 51964248601 passed the full distributed FP4 workflow with the framed transport switched to a compiled native C implementation. The original Python wire format is unchanged (MF4!, version 1, 50-byte header, payload length, peer ID, sequence, flags, and SHA-256 digest), so existing workers remain protocol-compatible.

The native implementation is in:
- `experiments/distributed_tcp_fabric/mf_tcp_native.c`
- `experiments/distributed_tcp_fabric/mf_tcp_protocol.py`
- `experiments/distributed_tcp_fabric/bench_mf_tcp_transport.py`
- `experiments/distributed_tcp_fabric/test_mf_tcp_native.py`

The C library now handles:
- TCP frame send and receive using native socket syscalls, poll() timeout handling, and partial-read/write loops.
- Header and payload transmission through one sendmsg() scatter/gather operation, reducing separate write calls.
- SHA-256 frame integrity checks using OpenSSL.
- FP4 nibble packing and unpacking, including odd-length padding validation.
- Native allocation and release of received payload buffers.

The Python protocol module automatically loads libmf_tcp_native.so when it is present. If it is absent, the original Python implementation remains available as a fallback. The Actions coordinator and each remote worker compile the C shared library before running; the coordinator also runs the transport/scheduler test suite and a Python-versus-C microbenchmark.

### Native transport verification

Run 51964248601 completed successfully:
- Coordinator: passed.
- Remote workers 2, 3, and 4: passed.
- Native library loaded: MF_NATIVE_TRANSPORT_ENABLED 1.
- Unit tests: 21 passed.
- Four logical peers connected; 32 coordinator FP4 tasks and 12 directed peer tasks passed.
- Worker 4 deliberately disconnected while holding task 9000; the coordinator detected EOF and reassigned the task successfully.
- Adaptive workload: 196,608 FP4 nodes completed, with zero queued work, zero in-flight leases, and zero coordinator errors.
- Final marker: MF_FRAMED_TCP_ADAPTIVE_RECOVERY_PASS.

### Local framing benchmark

The benchmark used a local UNIX socketpair to isolate framing and socket-call overhead. Each result is a request/response round trip with a 256-byte payload. It ran 1,000 iterations for each implementation on the coordinator runner.

| Metric | Python | Native C | Change |
|---|---:|---:|---:|
| Median round-trip | 0.041651 ms | 0.034410 ms | 17.4% lower |
| 95th percentile | 0.045076 ms | 0.041821 ms | 7.2% lower |
| Round trips / second | 23,173.5 | 27,271.8 | 17.7% higher |

This is a local transport microbenchmark, not a measurement of inter-runner WAN latency. The first sample showed a 17.4% lower native median, but a subsequent run after coalescing writes showed the native path slightly slower on that sample. The local measurements vary with runner load and are not sufficient to claim a consistent speedup. A separate same-connection WAN comparison has been added: it alternates Python and native-C batches on one persistent runner-to-runner TCP session, with the same payload sizes and per-frame correctness checks.

The implementation is a user-space native C transport using the operating system's TCP socket interface. It is not a Linux kernel module and does not replace the operating system TCP/IP stack. Moving framing and FP4 packing out of Python reduces interpreter overhead without requiring a custom kernel driver.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51964248601


## Same-connection Python versus native-C WAN benchmark

Added `experiments/distributed_tcp_fabric/bench_mf_tcp_wan_coordinator.py` and `bench_mf_tcp_wan_worker.py`, orchestrated by `.github/workflows/matrixflow-native-wan-benchmark.yml`. The test uses one coordinator runner and one remote worker. Both stay on one persistent TCP connection through the temporary reverse relay. The benchmark alternates Python and native-C frame send/receive batches, reversing order between repeats to reduce ordering bias. It tests 0-, 64-, 256-, 1,024-, and 4,096-byte payloads, validates every echoed byte, and reports median/p95 round-trip latency and round-trips per second.

This is still a measurement of the outbound TCP + relay route available in GitHub Actions, not direct peer sockets or an unrelayed public internet path. The benchmark run is linked at https://github.com/pirateal/MatrixFlow/actions/runs/51964705519.


The production framed worker and coordinator now both enable TCP_NODELAY on their persistent TCP sockets. This is a low-latency socket setting for small request/response frames; it does not change TCP reliability, routing, or the relay topology.

## FP4 batching and pipelined task windows

Run 51966397032 passed the full framed TCP worker workflow after adding bounded multi-frame writes and an eight-task in-flight window. The coordinator and worker now support `send_frames()`: it encodes several existing version-1 MatrixFlow frames into one bounded stream buffer, then writes that buffer with the native C `mf_send_raw()` path (or one Python `sendall()` fallback). The frame format and per-frame SHA-256 checks are unchanged.

Each connected worker was measured twice over the same persistent connection, using the same eight FP4 tasks and the same input values. Worker IDs 1 and 3 ran sequential mode first; IDs 2 and 4 ran batched mode first. The sequential reference completes one task/result/ack exchange before sending the next task. The batched mode sends all eight tasks, receives all eight heartbeat/result pairs, and sends all eight acknowledgements as batches. This creates an eight-task in-flight window and collapses eight serial request/response cycles into one task-window exchange.

Coordinator-observed times for eight tasks (8,192 FP4 nodes each):

| Worker | Sequential | Batched | Reduction | Speed factor |
|---|---:|---:|---:|---:|
| 2 (remote) | 1.2003 s | 0.2479 s | 79.4% | 4.84× |
| 3 (remote) | 0.6503 s | 0.0888 s | 86.3% | 7.32× |
| 4 (remote, recovery-test peer) | 0.9487 s | 0.1641 s | 82.7% | 5.78× |
| 1 (local coordinator runner) | 0.0206 s | 0.0203 s | 1.6% | 1.02× |

Across the three remote workers, mean coordinator-observed time fell from 0.9331 s to 0.1669 s for the eight-task window, an 82.1% reduction (about 5.59×). These are single-run timings on the temporary reverse-TCP relay route, not a universal speedup guarantee. They include network waits and coordinator verification work; the local worker shows that the batching change itself has little effect when there is no remote network round trip to hide.

The same successful run also passed the existing worker disconnect/reassignment test, peer all-to-all stage, adaptive FP4 scheduler, and integrity checks. Final totals: 64 core tasks, 524,288 core FP4 nodes, 4 batched task windows, 12 peer tasks, 9 scheduler tasks, 196,608 adaptive FP4 nodes, zero queued or in-flight tasks, and zero coordinator errors. The native library loaded successfully and all 23 tests passed.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51966397032

### Remote Python versus native-C comparison result

Run 51964705519 completed 2,400 verified request/response round trips on one persistent remote runner-to-coordinator TCP connection through the temporary relay. The median RTT results were:

| Payload | Python p50 | Native C p50 | Difference |
|---:|---:|---:|---:|
| 0 bytes | 79.1786 ms | 79.3002 ms | C 0.15% slower |
| 64 bytes | 79.2435 ms | 79.3336 ms | C 0.11% slower |
| 256 bytes | 79.3633 ms | 79.3914 ms | C 0.04% slower |
| 1,024 bytes | 79.5093 ms | 79.5317 ms | C 0.03% slower |
| 4,096 bytes | 158.4764 ms | 158.4083 ms | C 0.04% faster |

Throughput differences stayed within approximately ±1% across those payload sizes. The result does not show a material remote latency improvement from replacing Python frame I/O with C. The extra relay hop and TCP round-trip dominate the small amount of interpreter work. This is why MatrixFlow's next optimisation targets fewer round trips per task window, rather than expecting a language change to accelerate the network.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51964705519

## Directional CPU/memory streaming with reusable FP4 slabs

Run 51967471189 passed a new two-runner experiment that treats the TCP session as two concurrent data directions, with a bounded memory window between them. The coordinator's downlink sender and result receiver run concurrently. On the worker, a task reader, native FP4 compute pool, and result sender overlap: incoming tasks continue to arrive while completed results are pushed back on the same persistent full-duplex TCP connection.

Each worker has 16 reusable memory slots. Every slot has separate inbound and outbound bytearrays, so a task's input remains stable while the C transform writes the result into the paired outbound slab. A result returning to the coordinator restores one unit of downlink credit. This is implicit credit-based flow control: the sender can never have more than 16 tasks awaiting verified results. The worker uses a bounded queue and returns a slot to the free ring only after its result has been transmitted.

### Native memory path

Three additional native C operations support the memory data plane:
- `mf_recv_frame_into()` validates the normal MatrixFlow header and SHA-256 digest while receiving directly into a caller-owned bytearray slab; it avoids allocating a second Python payload object.
- `mf_transform_fp4_packed()` transforms the high/low nibbles directly in packed form, without expanding FP4 into a Python list of one-byte values.
- `mf_generate_fp4_packed()` fills the coordinator's task slab directly with deterministic packed FP4 input.

The Python adapter exposes `recv_frame_into()`, `send_frame_buffer()`, `generate_fp4_pattern_into()`, and `transform_fp4_packed_into()`. With the native library loaded, the C code operates on the caller-owned buffers. The standard operating-system TCP stack still copies data between kernel socket buffers and user memory; this is not hardware DMA or RDMA, and it does not give one runner direct access to another runner's physical RAM. The design avoids extra Python heap copies and keeps memory bounded and local to each runner.

### Verified two-runner result

Run 51967471189 completed with the native C library on both machines:

| Measurement | Result |
|---|---:|
| Tasks sent | 128 |
| Results verified | 128 |
| FP4 nodes computed | 4,194,304 |
| Packed task data downlink | 2,098,176 bytes |
| Packed results uplink | 2,098,176 bytes |
| Maximum coordinator in-flight tasks | 16 of 16 |
| Maximum worker slabs in use | 5 of 16 |
| Coordinator elapsed time | 0.583106 s |
| Effective verified FP4 rate | 7.19 million nodes/s |
| Combined two-way application payload rate | 7.20 MB/s |
| Worker C-kernel time summed across tasks | 0.005752 s |

The worker had at most five slabs occupied at once even though the coordinator reached the full 16-task credit window. Results were being transmitted and slots recycled while later tasks continued to arrive. This is the intended directional overlap. The result is one successful run on the temporary reverse-TCP relay path, not a general benchmark across arbitrary networks. It demonstrates 128 checked task/result round trips in a continuous bounded stream rather than waiting for an individual acknowledgement round trip after every task.

Coordinator and worker logs also reported `MF_DIRECTIONAL_MEMORY_STREAM_PASS` and `MF_DIRECTIONAL_WORKER_PASS`. The same workflow ran 26 unit tests, including direct-to-slab receive, buffer-capacity rejection, packed FP4 transform equivalence, and frame integrity; all passed.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/51967471189

### Next experiments

Promising follow-up directions are adaptive window sizing (4/8/16/32 slots based on measured result-return rate and slab occupancy), double-buffer prefetch for the worker's compute cores, and an isolated control/heartbeat lane so control frames cannot queue behind large data frames. True RDMA or remote-memory access would require compatible hardware and network support not present in these GitHub-hosted runners.

## Directional credit-window tuning and congestion boundary

Three same-session sweeps measured how many FP4 tasks should be allowed in flight before verified results return credit. Each phase used the same 32,768-node FP4 tasks, packed frame format, C transform, one persistent TCP connection and relay. The phase order was run forward and then in reverse to reduce warm-up/order bias. Every run validated every task result.

### Small-window sweep

Run 51967911068 tested windows 1, 4, 8, 16 and 32, with 48 tasks per phase and two observations per window. Mean verified rates:

| In-flight window | Mean FP4 nodes/s |
|---:|---:|
| 1 | 0.332 million |
| 4 | 1.789 million |
| 8 | 3.828 million |
| 16 | 6.584 million |
| 32 | 9.130 million |

The 32-task window was about 27.5 times faster than a single outstanding task in that run. The coordinator reached the configured credit limit in every phase.

### Medium-window sweep

Runs 51968049106 and 51968054048 tested windows 16, 32, 64 and 128, with 128 tasks per phase and two observations per window. Mean rates by run:

| Window | Run 51968049106 | Run 51968054048 |
|---:|---:|---:|
| 16 | 23.23 million | 4.10 million |
| 32 | 42.62 million | 8.06 million |
| 64 | 65.32 million | 13.40 million |
| 128 | 84.04 million | 18.17 million |

Absolute throughput varied by roughly four to five times between runs, consistent with variability in the temporary relay route. Both runs nevertheless showed higher throughput as the window increased from 16 to 128. The worker's maximum occupied slabs remained well below the reserved capacity, peaking at 12 in the 128-window tests.

### Large-window sweep

Runs 51968214731 and 51968219820 tested windows 32, 64, 128 and 256, with 256 tasks per phase and two observations per window:

| Window | Run 51968214731 | Run 51968219820 |
|---:|---:|---:|
| 32 | 11.72 million | 8.37 million |
| 64 | 14.09 million | 15.79 million |
| 128 | 10.24 million | 19.17 million |
| 256 | 8.12 million | 15.74 million |

At 256, one phase in each run suffered a large slowdown, and the mean did not reliably exceed the 64- or 128-window settings. The worker reserved 256 double-buffered slabs (about 8.4 MB), but observed occupancy still peaked at only 15. This is evidence of over-queuing and relay variability rather than a need for hundreds of active CPU buffers.

### Engineering conclusion

The useful static operating region measured in these sweeps was around **64–128 in-flight tasks**. A fixed 64-slot window is the conservative starting point because it reserves about 2.1 MB per worker for the paired 16.4 KB input/output slabs, while the 128-slot window reserves about 4.2 MB. A 256-slot window reserves about 8.4 MB and did not show a dependable throughput benefit. The adaptive controller described below now adjusts its task credits using result-return latency and worker slab occupancy instead of hard-coding a single window.

All sweep workflows passed their 26-test native transport and memory-slab suite. Runs: [small-window](https://github.com/pirateal/MatrixFlow/actions/runs/51967911068), [medium-window forward/reverse](https://github.com/pirateal/MatrixFlow/actions/runs/51968049106), [medium-window repeat](https://github.com/pirateal/MatrixFlow/actions/runs/51968054048), [large-window forward/reverse](https://github.com/pirateal/MatrixFlow/actions/runs/51968214731), and [large-window repeat](https://github.com/pirateal/MatrixFlow/actions/runs/51968219820).


## Adaptive AIMD directional credit controller

Five independent sessions have now exercised the adaptive credit controller on two separate GitHub-hosted CPU runners. Each session uses one persistent full-duplex TCP connection through the temporary Pinggy reverse relay, MatrixFlow's version-1 frame protocol, native C receive/send helpers, packed FP4 input/output buffers and bounded reusable worker slabs.

The coordinator starts with 16 task credits and maintains a target window between 8 and 128. It records the send time for each task and reads worker slab occupancy from RESULT frame flags. An EWMA of task-result RTT is compared with the lowest observed baseline:

- Add one credit after eight consecutive healthy samples while smoothed RTT is near its minimum and worker occupancy is low.
- After four repeated congestion samples, reduce the current target window by 30%. Congestion may be indicated by elevated RTT or worker slab pressure.
- Clamp the target between 8 and 128. Already-sent tasks cannot be recalled after a decrease, so the sender stops issuing new tasks until the outstanding work drains.

Five controller unit tests cover additive increase, multiplicative decrease on slab pressure, RTT-based decrease, min/max clamping and invalid telemetry. Each coordinator session compiled the native C transport and passed all **31 distributed tests** before the network run.

### Adaptive two-runner results

Every session completed and verified 512 tasks, or 16,777,216 FP4 nodes. Each direction carried 8,392,704 bytes of packed task/result data.

| Session / run | Final target | Max in flight | Max slabs | Mean RTT | Elapsed | Verified FP4 rate | Worker C-kernel time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · [51970363410](https://github.com/pirateal/MatrixFlow/actions/runs/51970363410) | 14 | 37 | 3 | 158.021 ms | 4.643 s | 3.61 M/s | 0.007819 s |
| 2 · [51970587707](https://github.com/pirateal/MatrixFlow/actions/runs/51970587707) | 71 | 63 | 7 | 123.884 ms | 2.584 s | 6.49 M/s | 0.018566 s |
| 3 · [51970686358](https://github.com/pirateal/MatrixFlow/actions/runs/51970686358) | 79 | 70 | 6 | 73.889 ms | 1.284 s | 13.07 M/s | 0.020538 s |
| 4 · [51973087578](https://github.com/pirateal/MatrixFlow/actions/runs/51973087578) | 79 | 70 | 8 | 114.088 ms | 1.990 s | 8.43 M/s | 0.018533 s |
| 5 · [51973251856](https://github.com/pirateal/MatrixFlow/actions/runs/51973251856) | 79 | 70 | 9 | 126.544 ms | 2.214 s | 7.58 M/s | 0.018032 s |

The first session rose from 16 to 37 credits, detected repeated RTT spikes and backed off to 8 before recovering to 14. The second session backed off early from 17 to 11, then climbed to 71. Sessions 3–5 steadily reached 79. The maximum outstanding count can temporarily exceed a newly reduced target because tasks already on the wire cannot be recalled.

The worker now also records total process CPU time. In the two instrumented sessions it used 0.080898 s and 0.109453 s of worker process CPU time, including its networking, protocol and compute work. The C-kernel timer is reported separately and sums the per-task native transform timings.

These are measurements on a temporary relay route, not universal speed guarantees or evidence of direct peer-to-peer TCP, zero-copy NIC transfers, RDMA or remote physical-memory access.

## Independent plain TCP control experiment

The plain-TCP implementation is intentionally independent of MatrixFlow. The files plain_tcp_fp4_coordinator.py and plain_tcp_fp4_worker.py use only Python's standard library: ordinary TCP sockets, sendall(), exact-length socket reads, a small PTCP binary header, SHA-256 payload checks, and a fixed 64-task in-flight window. There are no MatrixFlow imports, no MatrixFlow frame magic, and no native C library loaded by either process.

The data workload is the same as the adaptive sessions:
- 512 tasks, each containing 32,768 FP4 nodes.
- The same deterministic packed FP4 input pattern and the same transformation, (v*v + 3*v + worker_id + sequence) modulo 16.
- The same 8,392,704-byte downlink and 8,392,704-byte uplink application payload.
- Each returned result is checked against a separately generated expected result at the coordinator.

Four independent two-runner sessions passed all four baseline unit tests and verified every returned task.

### Plain TCP results

| Session / run | Fixed window | Mean RTT | P50 RTT | P95 RTT | Elapsed | Verified FP4 rate | Worker process CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · [51972417607](https://github.com/pirateal/MatrixFlow/actions/runs/51972417607) | 64 | 239.100 ms | 195.841 ms | 548.981 ms | 4.270 s | 3.93 M/s | 1.355870 s |
| 2 · [51972599400](https://github.com/pirateal/MatrixFlow/actions/runs/51972599400) | 64 | 130.043 ms | 87.408 ms | 379.630 ms | 2.212 s | 7.59 M/s | 0.759408 s |
| 3 · [51972728665](https://github.com/pirateal/MatrixFlow/actions/runs/51972728665) | 64 | 212.417 ms | 133.952 ms | 493.875 ms | 3.840 s | 4.37 M/s | 0.817832 s |
| 4 · [51972967551](https://github.com/pirateal/MatrixFlow/actions/runs/51972967551) | 64 | 292.141 ms | 256.412 ms | 511.012 ms | 3.238 s | 5.18 M/s | 1.317784 s |

The worker's measured Python FP4 transformation time was 1.312362 s, 0.735971 s, 0.789999 s and 1.272677 s respectively. Coordinator-side Python result verification took 2.365568 s, 1.316835 s, 2.432682 s and 1.912125 s. These timings show that ordinary TCP is quite capable of carrying the work, but the Python implementation spends substantial CPU time generating, transforming and verifying packed FP4 data.

The four baseline runs had a median verified rate of about **4.78 million FP4 nodes/s** and a median mean-RTT of about **225.8 ms**. Their end-to-end rates varied with the temporary relay conditions.

### What the first comparison establishes

The most useful near-matched pair is plain-TCP session 2 and adaptive MatrixFlow session 5:

| Measurement | Plain TCP · run 51972599400 | MatrixFlow · run 51973251856 |
|---|---:|---:|
| Tasks / FP4 nodes | 512 / 16.78 million | 512 / 16.78 million |
| Mean result RTT | 130.043 ms | 126.544 ms |
| Coordinator elapsed time | 2.211564 s | 2.213839 s |
| Verified FP4 rate | 7.586 M/s | 7.578 M/s |
| Worker process CPU time | 0.759408 s | 0.109453 s |
| Worker transform timing | 0.735971 s Python | 0.018032 s native C kernel |

The end-to-end throughput in this pair is effectively identical, and the measured mean RTTs are close. However, the MatrixFlow worker used about **6.9 times less process CPU time** for the same task count. This is the clearest early indication of a MatrixFlow implementation advantage: it performs the packed FP4 workload with substantially less worker CPU consumption. The native C transform and the MatrixFlow worker's four-thread execution are important contributors; this is not evidence that MatrixFlow changes how TCP itself works.

Across all sessions, the adaptive MatrixFlow median throughput was about 7.58 million nodes/s, while the plain TCP median was about 4.78 million nodes/s. That difference must not be presented as a controlled speedup: the MatrixFlow sessions had a lower median mean-RTT (123.9 ms versus 225.8 ms), and their relay conditions were not identical. Indeed, the close-RTT pair above delivered practically the same end-to-end throughput.

### Engineering conclusion

1. **Ordinary TCP is sufficient for communication.** It independently transferred and verified the full workload over two separate runners.
2. **MatrixFlow's strongest demonstrated difference is CPU efficiency.** In a near-matched pair, end-to-end rates were equal while the MatrixFlow worker required about 6.9 times less process CPU time.
3. **Network conditions dominate end-to-end variability.** These runs do not yet prove that MatrixFlow increases throughput over an ordinary TCP system under strictly controlled identical network conditions.
4. **The next decisive experiment is a crossover A/B test.** Run plain TCP and MatrixFlow alternately on the same two runners and relay session, reverse the order on repeats, and record worker process CPU, coordinator process CPU, RTT distributions, throughput and exact result validation.

The baseline code and its dedicated workflow remain independent of MatrixFlow's protocol and native transport:
- [Plain TCP coordinator](https://github.com/pirateal/MatrixFlow/blob/matrixflow-two-runner-fabric-v2/experiments/distributed_tcp_fabric/plain_tcp_fp4_coordinator.py)
- [Plain TCP worker](https://github.com/pirateal/MatrixFlow/blob/matrixflow-two-runner-fabric-v2/experiments/distributed_tcp_fabric/plain_tcp_fp4_worker.py)
- [Baseline tests](https://github.com/pirateal/MatrixFlow/blob/matrixflow-two-runner-fabric-v2/experiments/distributed_tcp_fabric/test_plain_tcp_fp4.py)
- [Baseline workflow](https://github.com/pirateal/MatrixFlow/blob/matrixflow-two-runner-fabric-v2/.github/workflows/plain-tcp-fp4-baseline.yml)
