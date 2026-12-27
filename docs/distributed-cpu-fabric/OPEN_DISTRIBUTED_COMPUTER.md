# Open Distributed Computer (ODC)

ODC is the next layer above the MatrixFlow TCP fabric: a coordinator and a changing set of compute workers behave as one logical task-processing machine.

The first implementation deliberately starts as a **distributed compute runtime**, not a complete distributed operating system. It establishes the node lifecycle, task contract, resource registration, heartbeats, leases, verification and recovery. It now also includes native packed-FP4 execution and a bounded content-addressed logical-memory object store. Persistent block storage and service hosting remain later layers.

## Architecture

~~~text
                    Open Distributed Computer
              +------------------------------------+
              | Coordinator                        |
              |                                    |
              |  node registry   task scheduler    |
              |  health monitor  lease/recovery    |
              |  result verifier  logical queue    |
              +-----------+------------------------+
                          |
          persistent outbound worker TCP sessions
             +------------+------------+
             |            |            |
         +----------------+  +----------------+  +----------------+
         | Compute node 1 |  | Compute node 2 |  | Compute node 3 |
         | 4 worker slots |  | 4 worker slots |  | 4 worker slots |
         +----------------+  +----------------+  +----------------+
~~~

Workers initiate TCP connections to the coordinator. This is suitable for the current temporary runner experiments because each worker can make an outbound connection through the existing reverse-TCP relay. It does not require Tailscale or a paid cluster manager.

## Current protocol and runtime

The module at experiments/distributed_tcp_fabric/odc_runtime.py provides both coordinator and worker modes. It reuses mf_tcp_protocol.py for versioned MatrixFlow frames and SHA-256 payload integrity.

The current message flow is:

1. HELLO: worker ID, hostname, CPU count, physical-memory estimate, roles and operation capabilities.
2. TASK_REQUEST: worker asks the coordinator for another unit of work.
3. TASK: coordinator grants a task with an attempt number (a lease).
4. MEMORY_GET / MEMORY_VALUE: worker retrieves an immutable object by SHA-256 address.
5. MEMORY_PUT / MEMORY_ACK: worker publishes a result object; the coordinator verifies and deduplicates it.
6. HEARTBEAT: worker reports liveness and renews its active task lease while computing.
7. RESULT: worker returns the task ID, attempt number and result digest.
8. ACK: coordinator independently recomputes and verifies the result.
9. DONE: coordinator tells a worker the task set has completed on its next task request.

At the minimum-worker quorum, the coordinator creates an initial task wave containing every registered worker slot. Each compatible slot receives one task before any slot can take a second task. This avoids a fast local process draining a small queue before higher-latency remote workers have received work. After that first wave, the scheduler is opportunistic: workers that finish sooner can request more work. Thus the initial distribution is fair, while later task counts naturally reflect compute and communication time.

If a worker connection disappears while it holds a task, the coordinator returns that task to the head of the pending queue. A retry receives a higher attempt number. The coordinator only accepts a result from the current worker and current attempt, so an old result cannot complete a task that has already been reassigned. The coordinator also records per-worker task counts and aggregates them by logical compute-node ID.

A shared session token is required by the network CLI. The token prevents accidental or unauthorised worker registration by parties that do not possess it; it does **not** encrypt the TCP stream. The MatrixFlow frame digest detects payload corruption but is not cryptographic peer authentication. Do not expose this prototype to an untrusted network with sensitive data. Use TLS or a protected tunnel for production deployment.

## Compute operations

Two fixed operations are currently available:

- sha256_batch: a deterministic CPU workload whose compact digest can be independently recomputed by the coordinator.
- fp4_transform: retrieves a packed FP4 input object from logical memory, applies the existing native C MatrixFlow nibble transform in the worker's memory, and publishes the packed output object back to logical memory.

For fp4_transform, the coordinator independently fetches the original input, computes the expected packed result with the same reference/native primitive, checks the returned content address, and compares the stored output bytes. The task is only marked complete after all checks pass. This is an operation kernel, not arbitrary remote command execution.

## Logical memory

The logical memory now has three possible layers:

- **Coordinator RAM store:** the default bounded content-addressed object store. Objects are immutable and addressed by SHA-256. Repeated writes deduplicate; reads verify the address again; capacity overflow is rejected rather than silently deleting data.
- **Coordinator disk store:** when started with `--memory-dir`, the coordinator uses a disk-backed content-addressed store. It writes objects to digest-named files using a temporary file plus atomic replacement, scans and verifies existing objects when reopened, and preserves them across coordinator process restarts. The configured capacity is checked at startup and on writes.
- **Worker-local LRU cache:** each worker process has a bounded local cache. A hit avoids a relay round trip; a miss retrieves the object through the worker's existing MatrixFlow-framed TCP session, verifies its SHA-256 address and stores it locally. Old cache entries are evicted when the configured byte budget is full.

The FP4 workload can share one immutable input matrix across many task leases. Each worker can fetch that input once and reuse it across later tasks. The current cache is process-local, so four worker slots on one host maintain four independent caches; host-shared cache memory is a future optimisation.

The disk store is local to the coordinator host, not a replicated storage cluster. The GitHub Actions test uses a temporary runner directory, so it validates process-restart persistence within a host but does not preserve data after that ephemeral runner is destroyed.

This is a **logical object space**, not a shared physical address space. It does not yet offer cache coherence, writable shared pages, eviction policies, persistence across coordinator restarts, or replica placement. The object store currently resides in coordinator RAM.

## Run locally

Build the optional native transport, then run the tests:

~~~bash
cc -O3 -Wall -Wextra -fPIC -shared experiments/distributed_tcp_fabric/mf_tcp_native.c -o experiments/distributed_tcp_fabric/libmf_tcp_native.so -lcrypto
PYTHONPATH=experiments/distributed_tcp_fabric python3 -m unittest experiments/distributed_tcp_fabric/test_odc_runtime.py -v
~~~

Start a coordinator with a session token and three expected worker slots:

~~~bash
export ODC_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py coordinator --host 0.0.0.0 --port 8771 --operation fp4_transform --tasks 48 --fp4-nodes 65536 --share-fp4-input --required-workers 3 --memory-dir /var/lib/odc/objects --memory-capacity-mb 4096 --auth-token "$ODC_AUTH_TOKEN"
~~~

A single worker process is useful for testing. To contribute several independent CPU slots from one host, use the worker-pool mode:

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py worker-pool --host COORDINATOR_HOST --port 8771 --worker-id-base 20 --node-id node-2 --count 4 --cache-capacity-mb 64 --auth-token "$ODC_AUTH_TOKEN"
~~~

The worker connection is outbound. The coordinator does not need an inbound connection to each worker. Each worker process advertises one logical CPU slot and the host CPU count separately.

## Three-node / 12-slot validation

The current workflow at .github/workflows/open-distributed-computer.yml uses three runner jobs as logical compute nodes:

| Logical node | Worker IDs | Slots |
|---|---|---:|
| Coordinator node | 1–4 | 4 |
| Remote node 2 | 20–23 | 4 |
| Remote node 3 | 30–33 | 4 |
| **Total** | | **12** |

The coordinator runner also starts four local worker processes. Two additional runner jobs each start four remote worker processes and connect outbound through the temporary reverse-TCP relay. One of those remote jobs also starts a dedicated service-role process with a disk-backed object store and node-info service. Before the FP4 workload completes, the coordinator discovers this remote provider and performs a content-addressed put/get round trip through the service router. The coordinator waits for all 12 compute sessions before starting the initial FP4 task wave.

Successful run: [GitHub Actions run 51979249679](https://github.com/pirateal/MatrixFlow/actions/runs/51979249679).

The coordinator completed 48 native packed-FP4 tasks and verified all 48 results. There were zero queued tasks, zero in-flight tasks, zero errors and zero reassignments. All 12 worker slots received an initial task. The subsequent opportunistic allocation was:

| Logical node | Worker slots | Completed tasks |
|---|---:|---:|
| Coordinator node | 4 | 40 |
| Remote node 2 | 4 | 4 |
| Remote node 3 | 4 | 4 |
| **Total** | **12** | **48** |

The coordinator-owned logical memory used 1,572,864 bytes of its 134,217,728-byte capacity; it recorded 144 object reads, 96 writes, zero misses and 48 deduplicated writes. The local node naturally received more follow-on tasks because its task requests do not cross the relay. This is a working placement baseline, not evidence that the remote network has equal latency or that every node contributes the same throughput.

A follow-on workflow now uses one shared FP4 input matrix and tests per-worker LRU cache reuse. Its results are reported separately from the successful 12-slot baseline above.

This proves a three-runner-job, 12-worker-slot **compute cluster** plus a separately addressed remote storage service for the duration of the workflow. GitHub-hosted runners and the free relay are ephemeral; this workflow does not create a permanent server or persistent machine.

## Service directory

Workers can advertise named services in their HELLO registration. A service record contains a name, version and capability list. The coordinator maintains a live registry keyed by service name and worker ID. When a provider disconnects, its service registrations are removed automatically.

Service names are limited to short identifiers containing letters, digits, dots, underscores and hyphens. For example, start a four-slot node that advertises an object-store service:

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py worker-pool --host COORDINATOR_HOST --port 8771 --worker-id-base 60 --node-id storage-node-1 --count 4 --service matrixflow-object-store --auth-token "$ODC_AUTH_TOKEN"
~~~

A client can ask the coordinator for current providers:

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py discover --host COORDINATOR_HOST --port 8771 --client-id 900 --service-name matrixflow-object-store --auth-token "$ODC_AUTH_TOKEN"
~~~

The discovery response contains provider worker IDs, node IDs, hostnames, service versions and capabilities. It returns an unavailable result when no provider is registered. Client-only sessions can discover services but cannot request compute tasks.

Service invocation is now implemented for dedicated service-role nodes. The coordinator selects a connected provider with the fewest pending calls, forwards a bounded JSON request over that provider's existing outbound TCP session, waits for the matching request ID, and returns the provider's result to the client. A disconnected provider fails pending calls rather than leaving clients waiting indefinitely; late responses are ignored.

Start a persistent object-store provider on a separate node:

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py service-worker --host COORDINATOR_HOST --port 8771 --worker-id 700 --node-id storage-node-1 --service matrixflow-object-store --service odc.node-info --store-dir /var/lib/odc/objects --capacity-mb 4096 --auth-token "$ODC_AUTH_TOKEN"
~~~

Call it through the coordinator (the caller does not connect directly to the provider):

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py call --host COORDINATOR_HOST --port 8771 --client-id 900 --service-name matrixflow-object-store --operation put --arguments-json '{"data_hex":"4d6174726978466c6f77"}' --auth-token "$ODC_AUTH_TOKEN"
~~~

The returned SHA-256 digest can then be used with the `get`, `contains`, or `delete` operations. `stats` reports provider-local storage use. Object payloads are limited to 6 MiB per request/response. The `odc.node-info` service provides `ping` and `info` operations. These are fixed built-in services; this protocol is not a general remote shell or arbitrary code execution facility.

The current request path is coordinator-mediated and uses one synchronous request per client connection. It does not yet provide streaming, multi-request multiplexing, durable queues, automatic retries after uncertain completion, or replicated object placement. A client timeout can leave the provider's operation completed even if the client did not receive the response; callers should use content-addressed, idempotent operations where possible.

Service registration and discovery are also available for compute worker slots. Only dedicated `service`-role sessions currently receive routed service calls; compute slots advertising a service are discoverable but are not service-call execution endpoints.

## What is deliberately not implemented yet

- Shared virtual memory or remote pointer dereferencing. Each node still owns its physical RAM.
- Persistent distributed block storage, replication and recovery. The current logical memory is RAM-only and coordinator-owned.
- Cache coherence, automatic eviction, ownership leases and object pinning for long-lived datasets.
- Streaming and multiplexed service calls, durable request queues, retry/idempotency records, replicated object placement, and host-shared worker caches.
- CPU/GPU resource-aware placement beyond advertising basic worker information.
- Coordinator replication or recovery if the coordinator itself disappears.
- Mutual TLS, encryption at rest, or production-grade identity management.
- Automatic runner replacement after the GitHub Actions execution limit.

## Next engineering stages

1. **FP4 performance comparison:** measure CPU seconds per verified FP4 node, coordinator CPU, memory traffic and end-to-end throughput against an ordinary TCP baseline.
2. **Resource-aware scheduling:** use measured worker throughput and memory pressure to adjust tile sizes and placement.
3. **Logical-memory refinement:** add object pinning, per-object metadata, bounded caching and transfer accounting.
4. **Storage nodes:** replicate immutable objects and maintain manifests on more than one worker.
5. **Service nodes:** add health-checked service registration and request routing.
6. **Coordinator recovery:** persist task state and allow a replacement coordinator to recover leases safely.

The design principle is event- and message-driven: each worker advances when it receives work or an event. There is no global clock synchronising the CPUs.
