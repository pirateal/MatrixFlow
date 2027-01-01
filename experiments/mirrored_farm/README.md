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

## Phase 1 qualification results — run 53118354594

**Result: PASS.** The run completed on 2027-01-01 with eight independent hosted runner VMs:

- Farm A: 2 x86-64 and 2 ARM64 workers.
- Farm B: 2 x86-64 and 2 ARM64 workers.
- All eight jobs completed successfully.
- Each node compiled the hardware-pool, distributed-storage and network code and passed 44 discovered tests (26 hardware-pool, 10 distributed-storage, 8 network-node tests). That is 352 successful test executions across the eight workers.
- Farm A published four independent 1 MiB deterministic fixtures (4 MiB total).
- Every Farm B worker downloaded and SHA-256-verified all four Farm A fixtures.
- Four Farm B acknowledgements covered 16 verified replica copies in total.
- Aggregate topology and integrity validation reported no errors.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53118354594

### Guest-visible hardware observations

The eight nodes each exposed 4 logical CPUs. The run's guest inventory reported approximately 15.3–15.6 GiB RAM and a 144.26 GiB root filesystem.

Observed L3 cache sizes varied substantially even within the same runner architecture and label:

- x86-64: three nodes exposed 480 MiB L3; one exposed 32 MiB.
- ARM64: three nodes exposed 128 MiB L3; one exposed 96 MiB.

The x86 inventory identified Intel Xeon 6975P-C and AMD EPYC 9V45 96-Core Processor hosts. The ARM CPU model field was not populated correctly in this run; the worker inventory parser has since been extended to query `lscpu` for model and guest topology data.

These results reinforce the need for per-node hardware discovery and cache-aware scheduling rather than assuming all runners behind one label are identical.

### Scope boundary

The successful Farm A-to-Farm B transfer used GitHub Actions artifacts as the handoff/storage relay. It proves independent runner execution, mirrored x86/ARM membership, and integrity-checked cross-farm data exchange. It does **not** prove a live worker-to-worker network path, independent farm controllers, or controller failover. Those remain separate qualification stages. A direct UDP/QUIC peer test is being run separately without Cloudflare ingress.

## Direct peer networking result — run 53118471710

The cross-farm x86-64/ARM64 direct-UDP experiment completed successfully as a workflow, including both worker jobs, cryptographic unit tests, STUN discovery, run-scoped X25519/AES-GCM rendezvous, and synchronized punch scheduling.

The actual data-plane result was negative:

- x86-64 sent 100 probes; received 0 peer probes and 0 acknowledgements.
- ARM64 sent 100 probes; received 0 peer probes and 0 acknowledgements.
- Both measured 100% probe loss; no RTT samples were available.
- No invalid packets were received.
- Both workers completed the 25-second probe window.
- The direct QUIC data transfer was not attempted because the UDP path prerequisite did not pass.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53118471710

Interpretation: authenticated control-plane rendezvous and synchronized coordination work, but this x86/ARM hosted-runner pair did not establish a direct UDP data path. NAT/firewall behavior or hosted-runner network policy may be preventing peer datagrams. This single run does not prove that every runner pair is incapable of direct UDP. A relay remains necessary as the reliable fallback; Cloudflare ingress has deliberately not been introduced in this experiment.

The first attempt failed before networking because the runner image lacked the `cryptography` dependency. The workflow now installs the existing pinned `aioquic==1.10.0` dependency, after which both cryptographic test suites passed and the network probe ran.
