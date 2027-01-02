# MatrixFlow Unified Distributed AI Architecture

Branch: \`matrixflow-unified-distributed-ai-v1\`. Main remains untouched.
CPU-only; x86_64 and ARM64 qualification.

## Objective
One fabric supports model capacity beyond a worker's RAM, lower latency where topology
permits, aggregate request throughput and native MatrixFlow FP4/cache-aware/sparse
execution. A single execution strategy is not imposed on every workload.

## Planes
1. Control: authenticated worker registration, resource telemetry, liveness, request
   reservations, replica selection and resource-aware scheduling.
2. Execution: replicated inference through existing engines, dense partitioning via
   existing llama.cpp RPC four-worker overlay, sequential pipeline, sparse expert dispatch and native CPU
   reference kernels.
3. Memory: immutable model-shard manifests, free-memory accounting, deterministic
   ownership, content-addressed chunk storage, direct worker transfer and SHA-256
   verification on write/read. This is not transparent shared RAM.
4. Adapters: existing model servers retain tokenizer, model graph, quantization and
   numerical semantics. MatrixFlow controls placement and transport.
5. Native research: packed FP4 node arithmetic (0..15), modulo-16 add, widened
   accumulator matrix kernels, cache-resident tiles, fusion, SIMD and expert routing.

## Scheduling
Filter unhealthy workers, insufficient free memory and exhausted concurrency first.
Then score queue pressure, registration RTT estimate, CPU load, memory pressure, model residency and cache working-set fit. Request
reservations make simultaneous requests visible to the scheduler. Shard placement
balances shard counts while respecting per-worker capacity.

## Execution modes
- Replicas: independent requests routed to model replicas; throughput objective.
- Dense partitioning: use a proven external runtime's RPC/layer-split support; capacity
  objective. Cross-worker tensor parallelism is not enabled by default.
- Pipeline: sequential stages move bounded activations between workers.
- Expert parallel: gate scores select top-k expert work, which is dispatched concurrently and results
  returned to the caller. The included expert kernel is a reference workload, not a
  claim of full checkpoint integration.
- Memory placement: immutable model shards receive explicit worker ownership and can
  be transferred to worker content-addressed stores with integrity verification.

## Qualification
The x86_64 and ARM64 workflow validates registration and worker-to-controller plus
controller-to-worker mutual TLS, authenticated dispatch, packed
FP4 operations, matrix arithmetic, cross-worker pipeline, parallel expert placement,
replica routing, model-shard placement, content-addressed transfer and remote digest
verification. A separate CPU-only Ollama qualification loads Qwen2.5 0.5B on two
independent replicas and verifies concurrent requests are routed to both nodes.

This does not prove a model larger than one worker can yet be loaded into a transformer
runtime from the distributed shards. It proves shard ownership, transfer and integrity.
A real model-runtime adapter is still required for that final capacity objective.

## Security
HMAC-SHA256 canonical-body signatures, timestamp windows and nonce replay protection
provide request authentication/integrity, not confidentiality. The runtime now
supports TLS server certificates and optional mandatory client certificates on both
controller and worker services. Outbound HTTPS clients load CA/client identities from
MF_TLS_CA, MF_TLS_CERT and MF_TLS_KEY. Deploy only on private trusted networks or
behind mutually authenticated TLS. Public exposure, certificate
rotation, durable leases, replicated registry state and controller election remain
hardening tasks.

## Next gates
Integrate the existing four-worker llama.cpp RPC overlay with the new scheduler and benchmark it end-to-end; add a real expert-aware checkpoint adapter;
load transferred checkpoint shards in the runtime; compare single-worker and distributed
capacity/latency; replace reference kernels only after numerical and performance
qualification; harden TLS, leases, reconnect and failover.
