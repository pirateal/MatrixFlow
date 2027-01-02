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
   existing llama.cpp RPC four-worker overlay, sequential pipeline, sparse expert dispatch and MatrixFlow CPU
   reference kernels.
3. Memory: immutable model-shard manifests, free-memory accounting, deterministic
   ownership, content-addressed chunk storage, direct worker transfer and SHA-256
   verification on write/read. This is not transparent shared RAM.
4. Adapters: existing model servers retain tokenizer, model graph, quantization and
   numerical semantics. MatrixFlow controls placement and transport.
5. Native compute research: packed FP4 node arithmetic (0..15), modulo-16 add, widened
   accumulator matrix kernels, cache-resident tiles, fusion, SIMD and expert routing.
   The current Python kernels are correctness references; optimized C/C++ kernels are
   a separate performance qualification gate.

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

### Latest run: 53276165477

[GitHub Actions run 53276165477](https://github.com/pirateal/MatrixFlow/actions/runs/53276165477) completed successfully:
- Ubuntu x86_64: compile and full mutual-TLS two-worker fabric qualification passed.
- Ubuntu ARM64: compile and full mutual-TLS two-worker fabric qualification passed.
- CPU Ollama: two independent Qwen2.5 0.5B model servers registered and served concurrent requests through MatrixFlow.

The fabric qualification moved 20 unique content-addressed shards (160 bytes), verified
all remote SHA-256 values, then repeated the transfer and skipped all 20 already-present
chunks. It also recovered the worker registry from SQLite after constructing a fresh
controller instance against the same database.

The real-model test's latest warm trial measured 0.418 s for two sequential requests
and 0.266 s for two concurrent requests (1.574x request-throughput ratio) on the same
GitHub-hosted runner. Earlier runs varied from 0.838x to 1.167x. These are small-sample
plumbing measurements on two model processes sharing one physical host, not proof of
a stable distributed speedup. A multi-runner benchmark is still required.

### Coverage and limits
The x86_64 and ARM64 workflow validates registration and worker-to-controller plus
controller-to-worker mutual TLS, authenticated dispatch, packed
FP4 operations, matrix arithmetic, cross-worker pipeline, parallel expert placement,
replica routing, model-shard placement, content-addressed transfer and remote digest
verification. A separate CPU-only Ollama qualification loads Qwen2.5 0.5B on two
independent replicas and verifies concurrent requests are routed to both nodes.

This does not prove a model larger than one worker can yet be loaded into a transformer
runtime from the distributed shards. It proves shard ownership, transfer and integrity.
The reference top-k MoE path does not yet extract expert weights from a real checkpoint.
The existing llama.cpp four-worker RPC workflow remains a separate dense-model backend
experiment rather than a fully integrated scheduler path.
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
