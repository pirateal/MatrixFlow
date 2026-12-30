# MatrixFlow managed WireGuard runtime — 2026-12-30

**Branch:** `matrixflow-managed-wireguard-fabric-v1`  
**Runtime qualification:** [GitHub Actions run 52719727123](https://github.com/pirateal/MatrixFlow/actions/runs/52719727123)  
**Control-plane + kernel qualification:** [GitHub Actions run 52719727211](https://github.com/pirateal/MatrixFlow/actions/runs/52719727211)

## Implemented

- `experiments/network_node/wireguard_runtime.py` applies an allow-listed MatrixFlow registry snapshot to an already-created Linux WireGuard interface.
- Validates node IDs, public keys, overlay addresses, uniqueness, active state and primary/standby role before changing the kernel peer set.
- Removes stale peers, configures active peer public keys and per-worker /32 AllowedIPs, ensures the overlay route is present, and enables IPv4 forwarding.
- By default only primary workers are installed in the data plane. Standby peers are included only when explicitly requested, allowing a controlled promotion step.
- Runtime reconciliation is idempotent for an already-present connected route and reports command failures with sanitized command context.
- `wireguard_runtime_test.py` covers peer reconciliation, stale-peer removal, invalid identities, standby policy, and an eight-node / four-primary + four-standby cohort.
- The kernel hub benchmark now invokes this same runtime reconciler inside the router network namespace; router peer configuration is no longer hand-written in the benchmark.

## Verified results

Run 52719727123:
- Registry tests: 6 passed on x86-64 and 6 passed on ARM64.
- Runtime tests: 6 passed on x86-64 and 6 passed on ARM64, including explicit eight-node 4-primary + 4-standby data-plane selection.
- Three-node WireGuard kernel hub test passed.
- Four-stream iperf3 throughput through the hub:
  - Worker A → Worker B: **2,069.548 Mbit/s**
  - Worker B → Worker A: **2,143.250 Mbit/s**
- Both directions completed through the central router namespace.

Run 52719238776:
- Runtime tests passed on both x86-64 and ARM64 (five tests at that revision).
- Eight-node registry registration and 4+4 route compilation passed.
- Earlier manually configured three-node WireGuard kernel hub measured 3,435.884 Mbit/s A→B and 3,459.506 Mbit/s B→A. This is a separate benchmark run and did not yet use the MatrixFlow runtime reconciler.

Run 52719727211:
- The integrated MatrixFlow runtime + kernel hub test passed on the GitHub-hosted x86-64 runner.
- The registry and runtime test suites passed on both x86-64 and ARM64.
- Four-stream routed throughput: 2,044.290 Mbit/s A→B and 1,980.585 Mbit/s B→A.

These are same-host Linux network-namespace/veth measurements. They demonstrate the MatrixFlow peer reconciliation path plus a functioning kernel-routed data plane locally. They are **not** cross-runner, WAN, or physical-cache-to-cache throughput measurements.

## Architecture decision

Use WireGuard in the Linux kernel as the preferred encrypted IP data plane when UDP reachability is available. MatrixFlow owns worker identity, peer allow-lists, overlay address allocation, primary/standby policy and reconciliation. Retain the existing authenticated TLS/Mux reverse-link path as a fallback transport for UDP-restricted environments.

The runtime currently assumes that the WireGuard interface exists and has its local private key, listen port, address and MTU configured. It reconciles peer membership and IP forwarding; it is not yet a complete long-running daemon, key manager, endpoint discovery service, or controller failover service.

## Important remote-connectivity blocker

The eight-node high-cache cohort was successfully acquired, but its direct authenticated UDP mesh test recorded zero received probes and zero acknowledgements across all 56 directed peer relationships. A runner's observed public egress address is not proof that the runner accepts inbound connections. A WireGuard hub on a GitHub-hosted runner is therefore not yet proven reachable by the other hosted runners.

Do not report the local 2.07–2.14 Gbit/s result as throughput between separate Xeon cache domains. Do not enable Pinggy, Cloudflare, or another public ingress service without explicit approval.

## Next engineering gates

1. Complete a safe router lifecycle service: interface creation, private-key handling, listen port, MTU, firewall checks, peer reconciliation, heartbeat expiry and bounded shutdown.
2. Add endpoint registration and authenticated worker-side configuration/reconnect with generation fencing.
3. Qualify whether a GitHub-hosted runner can be a directly reachable hub from the other cohort members. If not, stop and preserve the no-public-relay constraint rather than mislabeling a local test.
4. Once a reachable hub is authorized and proven, acquire eight 6975P-C runners, use one as router and seven as workers, then measure 1 KiB–4 MiB payloads, bidirectional saturation, RTT percentiles, packet loss, CPU use and SHA-256 integrity.
5. Add a second router and validate route convergence and worker reconnection after primary-router loss.


## Detailed throughput and hardware record

See [MatrixFlow routed WireGuard throughput and hardware](MATRIXFLOW_ROUTED_WIREGUARD_THROUGHPUT_AND_HARDWARE.md) for the benchmark topology, measured results, exact test scope, distinction from the eight-machine Xeon cache pool, and reproduction instructions.
