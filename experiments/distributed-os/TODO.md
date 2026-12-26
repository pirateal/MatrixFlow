# MatrixFlow Distributed Operating Environment — Engineering Checklist

## Milestones

- [x] Stage 1: Rust coordinator and persistent outbound-connecting node agent.
- [x] Stage 1: Node registration with hostname, OS, architecture, CPU count and RAM.
- [x] Stage 1: Periodic heartbeat and reconnect loop.
- [x] Stage 2 implementation: Shared live node registry and read-only HTTP JSON status endpoint.
- [x] Stage 2 implementation: Mark nodes offline after 10 seconds without heartbeat; allow re-registration.
- [x] Stage 2 validation: GitHub Actions build, two-agent registration, heartbeat and status API smoke test.
- [x] Stage 3 implementation: Typed task protocol, task IDs, leases, bounded retries and result verification.
- [x] Stage 3 implementation: Coordinator dispatches only registered safe task types; no arbitrary shell execution.
- [x] Stage 4 foundation: Checksummed object shards, order-independent reconstruction, corruption checks and bounded per-node LRU cache.
- [x] Stage 4 unit tests: 5 memory-sharding/cache tests pass; total Rust test suite 9/9.
- [x] Stage 4 integration (initial): Upload objects through coordinator, split into checksummed shards, dispatch to worker-local LRU caches, and record verified node ownership in `/status`.
- [x] Stage 4 integration validation: CI stored a 10-byte object as four shards across both worker agents; coordinator verified all four checksums/ownership records.
- [x] Stage 4 fetch: Workers return requested cached shards over their persistent connections; coordinator validates ownership/checksums and reconstructs the original byte stream.
- [x] Stage 4 fetch validation: CI stored `abcdefghij` as four shards across both agents, fetched it back, and verified exact hex `6162636465666768696a`; 10/10 Rust tests passed.
- [x] Stage 4 recovery implementation: Keep a coordinator recovery copy; when a worker expires, invalidate its placements and requeue lost or unacknowledged shards to surviving workers.
- [x] Stage 4 recovery validation: CI killed `ci-node-a`; coordinator marked it offline, requeued its two lost shards, and `ci-node-b` restored all four placements. The test verified one live node, four stored shards, and an empty recovery queue.
- [x] Stage 4 replication implementation: After primary placement, dispatch a second checksummed copy to a different online worker and track its owner separately.
- [x] Stage 4 replication validation: CI verified all four shards had a second copy on a different worker, terminated `ci-node-a`, promoted its surviving replicas on `ci-node-b`, and fetched/reconstructed the exact original object after failover.
- [x] Stage 5 foundation: Register FP4 modulo-16 add, XOR and multiply as typed worker operations with coordinator-side independent verification.
- [ ] Stage 5 follow-up: Packed multi-lane FP4 and multidimensional MatrixFlow lattice kernels with reference-vector tests.
- [ ] Stage 6: Authenticated TLS transport, node credentials and access controls.
- [ ] Stage 7: Benchmarks for scheduler overhead, task throughput, network transfer, cache hit rate and recovery.
- [ ] Stage 8: Windows service/agent and user-machine onboarding.
- [ ] Stage 9: Multi-host validation across genuinely separate computers.

## Current architecture

Each host runs a small agent. Agents initiate outbound connections to a coordinator. The coordinator tracks membership and exposes `GET /status` as JSON. Remote memory is planned as explicit objects and caches, not as pretend low-latency shared RAM.

## Safety boundary

The current prototype uses unauthenticated plaintext TCP and an unauthenticated read-only status endpoint. Keep it on localhost or a trusted isolated LAN only. Do not expose it to the public internet until TLS and node authentication are implemented.

## Validation honesty

Several agent processes on one runner validate the protocol but do not prove multi-host networking. Separate GitHub-hosted runners also cannot be treated as a single live cluster unless a real reachable relay/coordinator connection is established.
