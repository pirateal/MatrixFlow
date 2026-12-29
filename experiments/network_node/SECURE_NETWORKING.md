# MatrixFlow Secure Internal Network Design

**Status:** four-independent-runner overlay validated; production ingress not yet deployed  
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

The multiplexed transport now has an explicit orderly-shutdown exchange. The closing endpoint sends a run-session `SHUTDOWN` frame, waits briefly for `SHUTDOWN_ACK`, and only then closes the underlying transport. A peer that receives the marker wakes its stream pumps and exits without classifying the planned close as a transport read failure. Abrupt EOF and missing acknowledgements remain detectable as failures; this handshake is not a substitute for reconnect/re-formation.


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

The four-worker hosted-runner qualification is now complete. Run `52442409071` used one controller and four separate `ubuntu-24.04` GitHub-hosted worker jobs. All four workers authenticated using the run-scoped rendezvous and pinned TLS certificate, then each worker successfully exchanged test traffic with all three peers. The controller reported `OVERLAY_IPV4_ALL_TO_ALL_PASS`; each peer transfer carried 16,431 bytes with a SHA-256 digest, and aggregate router counters reported 650 packets, 429,696 bytes and zero drops. This is genuine cross-runner connectivity evidence, not merely a local multi-process test.

## 7. Deployment stages

### Stage A — internal protocol correctness
Complete compile, TLS, mux, routing, policy and local integration tests. Keep the test workflow short and CPU-only.

### Stage B — hosted-runner connectivity
**Initial four-worker qualification passed** on 2026-12-29. The controller's startup no longer treats public DNS propagation as a hard prerequisite: it publishes rendezvous once the Quick Tunnel URL is available, while workers retain bounded system-DNS/DoH connection retries. Run-scoped TLS pinning and GitHub-token worker authentication remain mandatory.

Next, add targeted failure/recovery tests: delayed DNS propagation, transient relay loss, worker reconnect and stale rendezvous rejection. Measure throughput and latency under small controlled payloads before increasing load. Do not run broad worker sweeps by default.

### Stage C — production ingress
Only after the internal fabric is verified, place a stable Cloudflare-managed ingress in front of the controller. Restrict the hostname/path, enforce TLS, apply rate limits and access policy, and keep MatrixFlow's own TLS pinning and worker authentication in place. Do not expose a generic proxy or unrestricted IP gateway.

### Stage D — distributed compute
Add Slurm or MatrixFlow-native scheduling only after every required control and data path has passed bidirectional reachability and integrity tests. Treat RDMA/RoCE as a separate transport capability that must be measured and verified; the WebSocket relay is not RDMA.

## 8. Current validation results

### Latest four-worker and shutdown qualification

GitHub Actions run [52446358133](https://github.com/pirateal/MatrixFlow/actions/runs/52446358133) completed successfully across all six jobs (preflight, controller and four independent workers). It reported all 12 directed peer transfers successful, 650 routed packets, 428,603 bytes and zero drops. All peer payload checksums matched. This run included the clean worker-exit handling but preceded the explicit MuxTunnel `SHUTDOWN`/`SHUTDOWN_ACK` protocol.

The explicit shutdown exchange is now implemented and its focused test passed in preflight run [52446611865](https://github.com/pirateal/MatrixFlow/actions/runs/52446611865). The test verifies that the receiver consumes the shutdown frame, acknowledges it, exits its reader without a `MUX_READ_ERROR`, and that the existing concurrent full-duplex stream test still passes. The complete preflight also passed the TLS, bridge-resilience, routing, integration and Slurm policy checks.

A new four-worker qualification is configured to hold the overlay for 25 seconds after the peer tests, long enough to cross the 20-second MuxTunnel heartbeat interval, before exercising the explicit shutdown exchange. Run [52446713635](https://github.com/pirateal/MatrixFlow/actions/runs/52446713635) is pending; do not treat the idle-heartbeat qualification as passed until all six jobs complete successfully.

### Repeated staggered four-runner qualification and teardown finding

GitHub Actions run [52447379774](https://github.com/pirateal/MatrixFlow/actions/runs/52447379774) completed successfully across preflight, controller and all four independent workers after the worker-side teardown was changed to request the MuxTunnel shutdown handshake. The deliberately staggered probes again passed all 12 directed peer transfers. Each transfer returned 16,431 bytes with matching expected content/SHA-256; router counters were 648 packets, 428,232 bytes and zero drops. Workers also exercised bounded DNS retry while the temporary ingress name propagated.

One qualification remains: the hosted logs still contain `MUX_READ_ERROR ConnectionError peer closed` during final teardown, despite all six jobs succeeding and the local SHUTDOWN/ACK test passing. Therefore this run confirms the packet fabric and staggered forwarding, but does **not** yet prove clean graceful shutdown across the WebSocket/TLS relay. The next teardown change should log whether each side receives `SHUTDOWN` and `SHUTDOWN_ACK`, then correct the transport ordering rather than suppressing the read error.

### Worker packet-forwarding lifetime correction

An older four-worker run exposed an intermittent ordering failure: workers 03 and 04 reported success, while workers 01 and 02 timed out reaching worker 03. Inspection found that a worker stopped its TUN transmit pump as soon as its own peer probes finished. Other workers could still be testing it, so it no longer returned their TCP responses. The worker now keeps both TUN transmit and receive forwarding active until the controller closes the generation.

The next qualification deliberately staggers probe starts (worker-03 starts first; workers 01, 02 and 04 start later) to verify that early-finishing workers remain reachable. It also holds the overlay across a heartbeat interval and then exercises acknowledged shutdown. The latest run is [52447004443](https://github.com/pirateal/MatrixFlow/actions/runs/52447004443); its preflight passed and its controller/four-worker jobs are running. The staggered cross-runner result is not yet qualified.


### Independent hosted-runner overlay

On 2026-12-29, GitHub Actions run [52442409071](https://github.com/pirateal/MatrixFlow/actions/runs/52442409071) completed successfully for commit
`b9902c69ae51e2dd9c33700fde2d6e2c13136a95`.

- Preflight: passed.
- Controller: passed; temporary ingress started, diagnostic DNS probe completed, and run-scoped rendezvous was published.
- Workers: all four passed TUN setup, authenticated controller connection and peer reachability tests.
- Authentication: four of four workers authenticated.
- Peer coverage: 12 directed worker-to-peer tests passed (each of four workers reached the other three).
- Payload integrity: every peer test exchanged 16,431 bytes and reported a SHA-256 digest.
- Router counters: 650 packets, 429,696 bytes, zero dropped packets.
- Controller emitted `OVERLAY_IPV4_ALL_TO_ALL_PASS`.

The run validates the four-runner IPv4 overlay over the temporary Cloudflare Quick Tunnel ingress. It does not yet establish production-grade availability, long-duration stability, high-throughput performance, RDMA, or production Cloudflare access controls.

### Earlier preflight correction

The earlier local preflight run `52441941519` passed all 12 steps. A preceding integration test had failed because it did not supply the controller TLS certificate and key. The test was corrected to generate a temporary certificate and pin its SHA-256 fingerprint on both workers. The security requirement was retained, not disabled.

### Resilience test coverage

Added `reverse_tcp_bridge_resilience_test.py` to the short preflight. It injects a DNS-over-HTTPS resolver failure followed by a successful fallback, verifies retry after a transient WebSocket connection error, confirms expired and wrong-commit rendezvous entries are skipped, and confirms stale-only rendezvous data times out. These are deterministic fault-injection/unit tests. The controller now releases a failed worker identity slot if its pre-overlay session fails, but only when that exact stream still owns the slot and before the overlay becomes ready. A regression test verifies a replacement stream can claim the slot, a late old handler cannot remove that replacement, and established overlay slots are not silently released. This covers safe retry during overlay formation, not transparent recovery after an established relay/session drops; established-session reconnection still requires a coordinated overlay re-formation protocol.

### Remaining work

1. Exercise an actual temporary ingress outage during overlay formation in a bounded hosted-runner test, without weakening TLS pinning or worker authentication.
2. Design coordinated overlay re-formation after an established relay/session drops; every replacement session must repeat TLS pinning, fresh challenge proof, GitHub Actions worker authorization, and run/commit rendezvous validation.
3. Benchmark small, medium and sustained bidirectional transfers; record throughput, latency, CPU and relay overhead.
4. Design stable Cloudflare ingress/access policy separately from the temporary Quick Tunnel used for qualification.
5. Only then progress to production external exposure and distributed compute scheduling.
