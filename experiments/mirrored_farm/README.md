# MatrixFlow mirrored dual-farm qualification v1

## Topology

This qualification uses eight independent GitHub-hosted Linux runner VMs:

- Farm A: two Ubuntu x86-64 nodes and two Ubuntu ARM64 nodes.
- Farm B: two Ubuntu x86-64 nodes and two Ubuntu ARM64 nodes.

Each node records guest-visible CPU, cache, memory, storage, network-interface and runtime inventory through the existing hardware-pool worker.

## Qualification coverage

1. Compile the existing hardware-pool, distributed-storage and network-node code.
2. Run their existing unit-test suites on every worker architecture.
3. Capture a hardware inventory from each worker.
4. Generate one deterministic 1 MiB data fixture on each Farm A worker.
5. Transfer Farm A artifacts through the GitHub Actions artifact service.
6. Have every Farm B worker verify all four Farm A fixtures using size and SHA-256.
7. Aggregate architecture balance, node manifests and replication acknowledgements.

## Important boundary

This first run validates mirrored membership, x86/ARM compatibility, existing local networking/storage tests, and cross-farm artifact-mediated data handoff. It does **not** claim live worker-to-worker MuxTunnel communication, independent farm controllers, direct peer routing, or controller failover. Those require a separate live transport experiment and durable controller state. We are intentionally not introducing Cloudflare ingress in this phase.

## Expected output

The workflow publishes:

- Per-node inventory and manifest artifacts (7-day retention).
- Per-node Farm B replication acknowledgements (7-day retention).
- An aggregate `summary.json` artifact (30-day retention).

The experiment is isolated on `matrixflow-mirrored-dual-farm-v1`; `main` is not modified.
