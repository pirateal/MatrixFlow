# MatrixFlow Unified Distributed AI Architecture

Branch: \`matrixflow-unified-distributed-ai-v1\`. Main remains untouched.
CPU-only; x86_64 and ARM64 qualification.

## Objective
One fabric supports model capacity beyond a worker's RAM, lower latency where topology
permits, aggregate request throughput and native MatrixFlow FP4/cache-aware/sparse
execution. A single execution strategy is not imposed on every workload.

## Planes
1. Control: authenticated worker registration, resource telemetry, liveness, scheduling.
2. Execution: replicated inference through existing engines, dense partitioning via
   existing llama.cpp RPC, sequential pipeline, sparse expert dispatch and native CPU
   reference kernels.
3. Memory: immutable model-shard manifests, free-memory accounting, deterministic
   ownership. This is not transparent shared RAM.
4. Adapters: existing model servers retain tokenizer, model graph, quantization and
   numerical semantics. MatrixFlow controls placement and transport.
5. Native research: FP4, cache-resident tiles, fusion, SIMD and expert routing.

## Scheduling
Filter unhealthy workers, insufficient free memory and exhausted concurrency first.
Then score queue pressure, RTT, CPU load, memory pressure and model residency. Initial
policy is deterministic and explainable.

## Security
HMAC-SHA256 canonical-body signatures, timestamp windows and nonce replay protection
provide request authentication/integrity, not confidentiality. Deploy only on private
trusted networks or behind mutually authenticated TLS. Public exposure, certificate
rotation, durable leases, replicated registry and controller election are not yet
implemented.

## Qualification
The workflow runs the same two-worker HTTP fabric test on Ubuntu x86_64 and ARM64.
It checks registration, authenticated dispatch, FP4 vector correctness, pipeline
execution, parallel reference experts, distributed shard placement and unsigned
request rejection. Passing does not prove transformer speedup, model accuracy or
arbitrary MoE checkpoint partitioning.

## Next gates
Pin and benchmark llama.cpp RPC end-to-end; add live replica routing and health checks;
integrate a real MoE checkpoint through an expert-aware runtime; verify shard hashes
and resumable transfer using MatrixFlow content-addressed storage; replace reference
kernels only after correctness and performance qualification; harden TLS, leases,
reconnect and failover.
