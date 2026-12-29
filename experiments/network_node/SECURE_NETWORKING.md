# MatrixFlow Secure Internal Network Design

**Status:** staged implementation and local integration validation  
**Branch:** `matrixflow-internal-network-secure-v1`  
**Scope:** authenticated worker-to-worker transport, constrained routing, and a later external ingress boundary.

## 1. Objective

Build a communications fabric for independently hosted MatrixFlow compute nodes. Nodes must be able to exchange data in both directions without accepting unsolicited inbound connections on the runner host.

The first supported deployment model is outbound-only worker connections to a controller. The controller authenticates workers and joins explicitly authorized streams. This is a relay topology, not a direct peer-to-peer path.

## 2. Current components

| Component | Responsibility |
|---|---|
| `secure_tls_stream.py` | TLS 1.3 byte stream and SHA-256 certificate pin verification |
| `reverse_tcp_bridge.py` | WebSocket transport, worker challenge/response, run-scoped rendezvous and peer routing |
| `tcp_mux.py` | Bounded multiplexed full-duplex streams and heartbeat frames |
| `virtual_port_map.py` | Stable worker address registry and exact service-port mapping |
| `tun_mux_overlay.py` | Fixed-subnet IPv4 packet router over authenticated worker streams |
| `slurm_port_policy.py` | Direction-aware allowlist for Slurm control, daemon and job-step ports |

The TUN overlay is intentionally narrow: IPv4 only, MTU 1400, ICMP/TCP/UDP only, registered source addresses only, and registered destination workers only. It is not a default-route gateway and must not forward arbitrary internet traffic.

## 3. Trust boundaries and authentication

1. Each worker initiates its own outbound transport connection.
2. The controller creates a fresh, run-scoped TLS certificate and private key.
3. The controller publishes the certificate SHA-256 fingerprint in a short-lived rendezvous record.
4. Workers retrieve rendezvous through the authenticated GitHub API and pin the controller certificate before sending application data.
5. The controller sends a random challenge. The worker proves possession of its job-scoped GitHub token using HMAC-SHA256.
6. The controller validates that token against the expected repository, run, branch, commit and worker identity before admitting the worker.
7. The rendezvous/OIDC credential and worker credential are separate roles and must not be interchanged.

The Cloudflare Quick Tunnel used by existing hosted-runner experiments is only a temporary reachable ingress/relay. It must not terminate or inspect the MatrixFlow TLS session. The worker-to-controller TLS layer remains end-to-end through that relay.

## 4. Routing and resource controls

- Worker IDs and virtual addresses come from a fixed registry.
- A worker may claim only its registered source IPv4 address.
- Unknown destination addresses and self-routes are rejected.
- Inbound stream types are explicitly allowlisted.
- TCP service routes resolve through a named virtual-port registry; no arbitrary host, DNS name, port or shell command is accepted.
- Multiplexed OPEN handling is bounded to 64 concurrent setup operations.
- Overlay packet, byte and per-worker quotas are enforced.
- Connection admission is bounded.
- Slurm port policy is directional: controller, slurmd and job-step paths are not treated as interchangeable.
- Logs should record event type, worker ID, route identity, byte/packet counts and failure class; never log bearer tokens, private keys or raw authentication proofs.

## 5. Failure and recovery behaviour

The transport should fail closed:
- A failed certificate pin, invalid HMAC, mismatched run identity, unknown worker, spoofed source address or unapproved route must reject the session or packet.
- A dropped transport closes affected streams. It must not silently migrate an authenticated session to a different worker identity.
- Reconnection must repeat rendezvous, TLS pinning and worker authentication. Old run records must not be accepted for a new run attempt.
- A replacement connection must not be admitted after the cluster enters its ready state unless an explicit recovery protocol is implemented and tested.
- Quota exhaustion must stop forwarding rather than bypass limits.

## 6. Test evidence

The GitHub Actions workflow `.github/workflows/matrixflow-secure-network-preflight.yml` performs a short Ubuntu 24.04 validation run:

- Python compile checks.
- TLS 1.3, bidirectional data, certificate pinning and invalid-pin rejection.
- Concurrent multiplexed stream and heartbeat tests.
- Virtual address and service-port policy tests.
- Two-worker bidirectional reverse-link integration with four concurrent streams.
- IPv4 overlay packet routing in both directions and spoofing rejection.
- Four-client local overlay integration.
- Slurm port-direction policy and benchmark parser tests.

A passing local integration test proves the protocol and routing logic across separate processes on one runner. It does **not** prove that separate GitHub-hosted runners can currently join the fabric. That requires a separate multi-runner workflow and a reachable rendezvous/relay endpoint.

## 7. Deployment stages

### Stage A — internal protocol correctness
Complete compile, TLS, mux, routing, policy and local integration tests. Keep the test workflow short and CPU-only.

### Stage B — hosted-runner connectivity
Use a small two-worker experiment first, then four workers only after the two-worker path is stable. Measure authenticated join time, reconnect behaviour, bidirectional byte counts, integrity hashes, per-worker throughput and controller resource use. Do not run broad worker sweeps by default.

### Stage C — production ingress
Only after the internal fabric is verified, place a stable Cloudflare-managed ingress in front of the controller. Restrict the hostname/path, enforce TLS, apply rate limits and access policy, and keep MatrixFlow's own TLS pinning and worker authentication in place. Do not expose a generic proxy or unrestricted IP gateway.

### Stage D — distributed compute
Add Slurm or MatrixFlow-native scheduling only after every required control and data path has passed bidirectional reachability and integrity tests. Treat RDMA/RoCE as a separate transport capability that must be measured and verified; the WebSocket relay is not RDMA.

## 8. Current validation result

On 2026-12-29, GitHub Actions run 52441885983 completed successfully for commit
`81301a145fd22d435c6dbb6d4f59f5da78eb74be`. All preflight steps passed.

The preceding run, 52441832344, exposed a stale integration test that did not supply the controller TLS certificate and key. The test was corrected to generate a temporary certificate, pin its SHA-256 fingerprint on both workers, and pass the credentials to the controller. The security requirement was retained; it was not disabled to make the test pass.
