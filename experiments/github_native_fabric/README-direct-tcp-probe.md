# MatrixFlow Five-Runner Direct TCP Reachability — Initial Result

Date: 2026-12-28
Branch: `matrixflow-cache-hunter-v1`
Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52202217654
Probe: `experiments/github_native_fabric/tcp_reachability_probe.py`

## Result

The five-runner cohort acquired successfully and all five workers completed the probe. Each worker launched a temporary TCP listener process on a role-specific port, published its public-facing address as a short-lived workflow artifact, waited for all five endpoints, and attempted outbound TCP handshakes to each of the other four workers. The initial run did not include a local loopback readiness handshake before endpoint publication.

| Metric | Result |
|---|---:|
| Workers | 5 |
| Unique advertised public-facing IPs | 5 |
| Directed peer connection attempts | 20 |
| Successful TCP connections | 0 |
| Failed connections | 20 |
| Failure mode | Connection timeout |
| Workflow conclusion | Success (diagnostic completed) |

All five workers reported `TCP_DIRECT_SUMMARY ... outbound_pass=0/4`. Every directed attempt timed out. The endpoint IPs observed were distinct across the five workers.

## Interpretation

This is strong evidence that the tested GitHub-hosted runner environment does not permit direct inbound TCP connectivity between these ephemeral worker VMs on the tested ports, but the first run's listener readiness was not independently verified by loopback. The four successful loopback checks in the follow-up support that the listener process can bind locally; the cancelled fifth job prevents a complete repeated mesh test. It is not evidence that TCP is generally unsuitable, nor that all GitHub networking paths are blocked. The probe tested one direct public-IP listener topology and one port range.

The earlier five-node FP4 artifact experiment remains valid as a store-and-forward exchange, but it is not a live peer network. This test establishes the distinction empirically.

## Next engineering direction

1. Keep the five-worker limit and bounded acquisition window.
2. Prototype a reverse-connection relay: every worker initiates outbound TCP/TLS to a coordinator, avoiding inbound listener requirements.
3. Exchange small run-scoped FP4 packets through that relay and measure RTT, throughput, CPU cost, and integrity.
4. Compare relay transport with a secure overlay (for example, WireGuard/Tailscale) only when credentials and a reachable coordination endpoint are available.
5. Treat RDMA/RoCE as a separate capability-gated path; these hosted runners have not demonstrated RDMA devices or an RDMA-capable network.

## Security and measurement notes

The current probe uses a run-scoped handshake marker for test correlation; it is not cryptographic peer authentication and carries no sensitive payload. The temporary listeners are stopped at job cleanup. Public-facing IP addresses are recorded in workflow logs/artifacts for diagnosis; do not treat them as stable worker identities.

No claim is made about physical NIC topology, dedicated hardware, RDMA, or general network policy beyond this measured test.
