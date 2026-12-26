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
         +---v---+    +---v---+    +---v---+
         | CPU 2 |    | CPU 3 |    | CPU 4 |
         |compute|    |compute|    |compute|
         +-------+    +-------+    +-------+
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

If a worker connection disappears while it holds a task, the coordinator returns that task to the head of the pending queue. A retry receives a higher attempt number. The coordinator only accepts a result from the current worker and current attempt, so an old result cannot complete a task that has already been reassigned.

A shared session token is required by the network CLI. The token prevents accidental or unauthorised worker registration by parties that do not possess it; it does **not** encrypt the TCP stream. The MatrixFlow frame digest detects payload corruption but is not cryptographic peer authentication. Do not expose this prototype to an untrusted network with sensitive data. Use TLS or a protected tunnel for production deployment.

## Compute operations

Two fixed operations are currently available:

- sha256_batch: a deterministic CPU workload whose compact digest can be independently recomputed by the coordinator.
- fp4_transform: retrieves a packed FP4 input object from logical memory, applies the existing native C MatrixFlow nibble transform in the worker's memory, and publishes the packed output object back to logical memory.

For fp4_transform, the coordinator independently fetches the original input, computes the expected packed result with the same reference/native primitive, checks the returned content address, and compares the stored output bytes. The task is only marked complete after all checks pass. This is an operation kernel, not arbitrary remote command execution.

## Logical memory

The current logical memory is a coordinator-owned, bounded content-addressed object store. Objects are immutable and addressed by SHA-256. Repeated writes deduplicate; reads verify the address again; capacity overflow is rejected rather than silently deleting data. Workers retrieve and publish objects through MatrixFlow-framed TCP messages on their existing session.

This is a **logical object space**, not a shared physical address space. It does not yet offer cache coherence, writable shared pages, eviction policies, persistence across coordinator restarts, or replica placement. The object store currently resides in coordinator RAM.

## Run locally

Build the optional native transport, then run the tests:

~~~bash
cc -O3 -Wall -Wextra -fPIC -shared experiments/distributed_tcp_fabric/mf_tcp_native.c -o experiments/distributed_tcp_fabric/libmf_tcp_native.so -lcrypto
PYTHONPATH=experiments/distributed_tcp_fabric python3 -m unittest experiments/distributed_tcp_fabric/test_odc_runtime.py -v
~~~

Start a coordinator with a session token:

~~~bash
export ODC_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py coordinator --host 0.0.0.0 --port 8771 --required-workers 3 --auth-token "$ODC_AUTH_TOKEN"
~~~

On each compute node, use the coordinator's reachable host and port and the same token:

~~~bash
PYTHONPATH=experiments/distributed_tcp_fabric python3 experiments/distributed_tcp_fabric/odc_runtime.py worker --host COORDINATOR_HOST --port 8771 --worker-id 2 --auth-token "$ODC_AUTH_TOKEN"
~~~

The worker connection is outbound. The coordinator does not need an inbound connection to each worker.

## Four-runner validation

The workflow at .github/workflows/open-distributed-computer.yml starts one coordinator runner and three worker runners. The coordinator publishes a short-lived endpoint and session token as a workflow artifact. Workers download those connection details, connect through the temporary reverse-TCP relay and process one common task queue. The workflow now runs the native FP4 task operation: one coordinator runner and three worker runners process 48 FP4 tiles through the shared logical-memory object store. It checks that every task was verified and that workers disconnect cleanly.

This proves a four-runner **compute** cluster for the duration of the workflow. GitHub-hosted runners are ephemeral and this workflow does not make a permanent server or a persistent machine.

## What is deliberately not implemented yet

- Shared virtual memory or remote pointer dereferencing. Each node still owns its physical RAM.
- Persistent distributed block storage, replication and recovery. The current logical memory is RAM-only and coordinator-owned.
- Cache coherence, automatic eviction, ownership leases and object pinning for long-lived datasets.
- Long-running services, service discovery and routing.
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
