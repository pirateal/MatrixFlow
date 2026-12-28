# MatrixFlow Network Node v0.1

This is the first executable network-node prototype, not a VPN wrapper.

## Current scope
- The node initiates an outbound TCP connection to a controller. This is deliberate: hosted runners often do not accept unsolicited inbound connections.
- TLS protects the transport; a challenge-response HMAC authenticates the node.
- The controller can send bounded protocol operations: ping, inventory, and FP4 vector-add tasks. The node never executes arbitrary shell commands.
- FP4 cells are packed two per byte; the task returns a SHA-256 digest and carry count.
- The node retries the outbound connection after transport failures.

## Run locally
Create a temporary test certificate, then:
```bash
python -m unittest -v
python integration_test.py
```
The integration test starts a TLS controller and a node on loopback, authenticates, exchanges messages in both directions, sends a 257-cell FP4 task, checks the packed result and digest, and shuts down cleanly.

## Deployment shape
Run the controller on a reachable host with a DNS name and trusted TLS certificate. Start the node with that host, its CA certificate, a unique node ID, and a high-entropy shared token. Keep the token out of source control. The hosted runner's egress IP is not assumed to be a stable inbound endpoint.

## Explicit limitations
v0.1 proves a secure reverse control channel and remote computation dispatch. It does **not** yet implement arbitrary IP forwarding, SOCKS, NAT, WireGuard, multi-node scheduling, or a production relay. Those are subsequent layers. The next network milestone is a policy-limited TCP stream-forwarding task over the authenticated channel, followed by multi-node task scheduling. Do not expose this prototype as a public gateway until authorization, rate limits, destination allowlists, audit logs, and operational controls are added.


## Two-architecture packet exchange (verified)
The `matrixflow-two-node-network.yml` workflow starts independent Ubuntu x86-64
and ARM64 workers. They exchange 256-byte packets through the GitHub issue
comment API and verify each received packet with SHA-256. This confirms
cross-architecture packet serialization and integrity, but the relay is not a
direct network path. Successful run:
https://github.com/pirateal/MatrixFlow/actions/runs/52220654584

## Direct UDP connectivity probe (next stage)
Run `.github/workflows/matrixflow-direct-udp.yml` manually from the
`matrixflow-three-architecture-lab` branch. It starts one x86-64 and one ARM64
worker, discovers each worker's public UDP mapping with STUN, then exchanges
authenticated test datagrams directly between those endpoints.

GitHub issue comments are used only for rendezvous. The endpoint records are
encrypted and authenticated with a per-run key shared through a workflow job
output; raw public IP/port values are not posted in plaintext. The UDP data
packets do not travel through GitHub. The probe sends bounded 256-byte payloads,
verifies packet HMAC and SHA-256, and records sent/received counts.

A successful receive proves a direct UDP path between these two hosted workers
for that run. A failure may indicate blocked UDP, symmetric NAT, or incompatible
mapping behaviour; it does not by itself prove that all direct connectivity is
impossible. TCP/QUIC relay fallback remains necessary for arbitrary networks.

This probe does not forward user traffic, scan ports, or execute remote
commands. Traffic forwarding remains a separate, policy-controlled milestone.


## Controlled TCP egress proof-of-concept

The node now supports a bounded `tcp_exchange` operation over its authenticated
outbound TLS session. This is a request/response transport primitive, not a
general-purpose TCP tunnel or IP router.

Safety and resource limits in this first version:
- The node accepts only exact operator-configured IP-literal-and-port
  destinations supplied with repeatable `--allow-destination IP:PORT` options.
- DNS names are rejected to avoid hostname/DNS-rebinding ambiguity.
- Each request and response is limited to 64 KiB.
- Upstream connect and read operations have 3-second timeouts.
- The controller cannot ask the node to execute shell commands or select an
  unapproved destination.
- The response includes byte counts and a SHA-256 digest.

The ARM64 integration test starts a local TCP echo service, authorizes only its
loopback address and ephemeral port, sends a request through the TLS node
channel, and verifies the returned bytes and digest. A passing loopback test
validates the protocol path; it does not yet prove forwarding between separate
machines.

Next steps are a persistent, multiplexed stream protocol with per-stream
identities, flow control, idle timeouts, connection quotas, audit events, and
explicit destination policies. Only after those controls are tested should we
consider a user-facing TCP proxy. Unrestricted IP forwarding/NAT remains out of
scope for this prototype.


## Multiplexed TLS reverse-link TCP fabric (new prototype)

The first implementation joins the authenticated outbound worker session to
`tcp_mux.py`. Each worker keeps an outbound TLS connection to the controller;
the controller can route a stream from one worker through the source worker's
multiplexer, then over the target worker's own TLS reverse link, and finally
to a target-local TCP service.

The route is deliberately constrained:
- Controller policy is an exact `source:target=IP:PORT` allowlist.
- Each target worker separately allowlists its own local IP:port destinations.
- The worker-side forwarding listener binds to loopback by default.
- Stream IDs use opposite parity in the two directions, so simultaneous opens
  do not collide.
- No shell execution, general IP routing, DNS lookup, or arbitrary destination
  access is provided.

Run the integration test on Linux with Python 3.12 and OpenSSL:

```bash
python -m py_compile experiments/network_node/tcp_mux_fabric.py
python experiments/network_node/tcp_mux_fabric_test.py
```

The test starts a TLS controller and two independent worker processes. Both
workers initiate outbound TLS connections. It tests TCP from worker A to a
TCP service on worker B and in the reverse direction, with four concurrent
streams and byte-for-byte/SHA-256 validation.

**Scope distinction:** the initial integration test uses separate local
processes on one Linux host. It validates TLS/multiplexer/controller routing
and worker-to-worker byte flow, but it is not yet a four-machine or four-GitHub
runner test. Multi-runner deployment still requires a reachable controller
endpoint or a supported outbound relay path.


## Separate GitHub runner test (manual dispatch)

A second transport path is available for hosted runners that cannot accept inbound
TCP connections. The controller runner starts a temporary Cloudflare Quick
Tunnel to a local WebSocket endpoint. Each worker initiates outbound WSS and
uses the same `MuxTunnel` protocol. The Cloudflare edge relays the WebSocket
connection; this is **not** direct runner-to-runner networking.

The temporary endpoint is published to issue #526 for rendezvous. The
controller's URL announcement is accepted only when it is authored by
`github-actions[bot]` and carries a valid GitHub OIDC token for the same
repository, ref, workflow run, and run attempt. Worker sessions authenticate
with a separate OIDC audience. The OIDC bearer token for rendezvous is never
accepted as a worker credential. The workflow uses run/attempt-scoped markers
so stale comments cannot satisfy a rerun.

The manual workflow starts three independent Ubuntu x86-64 jobs:
- `remote-controller`: hosts the WebSocket fabric and outbound Quick Tunnel.
- `remote-worker-a`: connects outward and forwards to worker B's local test service.
- `remote-worker-b`: connects outward and forwards to worker A's local test service.

Each worker runs two simultaneous TCP streams. Across both remote runners,
four concurrent streams are tested in both directions with byte equality and
SHA-256 verification. The only permitted service destination is
`127.0.0.1:19391`; the worker-side local proxy binds to loopback on
`127.0.0.1:19392`. The remote tunnel jobs run only on manual dispatch, not on
every push.

To run the remote pilot, open the **MatrixFlow TCP Multiplexed Reverse Tunnel
Test** workflow in GitHub Actions, choose branch
`matrixflow-three-architecture-lab`, and select **Run workflow**. Inspect the
three `remote-*` jobs for `BOTH_REMOTE_WORKERS_CONNECTED`,
`REMOTE_RUNNER_TCP_STREAMS_PASS`, and
`TWO_REMOTE_WORKERS_BIDIRECTIONAL_PASS`.

Quick Tunnels are temporary development endpoints and are not a production
transport. This pilot validates two remote workers through a central relay;
it does not validate direct peer links, stable virtual IP addresses, RDMA, or
Slurm. The next stage after a successful run is a four-worker test with fixed
virtual port mappings and bounded Slurm communication ports.

## Authenticated multi-worker reverse TCP bridge (verified)

The next transport stage is implemented in `reverse_tcp_bridge.py`. Each worker
opens its own outbound WebSocket connection to a temporary controller ingress.
The controller authenticates the worker against the current GitHub Actions run,
then creates a separate `MuxTunnel` for that worker. A source worker can open a
stream naming an approved peer worker and service; the controller opens the
matching stream over the peer's reverse link and joins the two stream endpoints.

This pilot deliberately exposes one named service (`echo`) rather than arbitrary
IP addresses or ports. Worker IDs, repository, run ID, branch, commit, and active
matrix job name are checked. Workers use their own short-lived, read-scoped
GitHub Actions token for proof of possession; no shared token is placed in
workflow outputs. WebSocket/TLS provides the reachable ingress while the
MatrixFlow multiplexer carries the stream frames.

Verified GitHub Actions run:
https://github.com/pirateal/MatrixFlow/actions/runs/52228643324

Observed result:
- One controller runner plus two independent worker runners.
- Both workers initiated outbound connections; neither needed an inbound port.
- `worker-01` opened a TCP stream to the allowlisted `echo` service on
  `worker-02`, routed through the controller's two reverse links.
- 262,178 response bytes were returned and compared byte-for-byte.
- Source and controller reported SHA-256
  `b3815a748ff1928938e594070025098e12ea819b0d70d97732a1bc5bc9b24c83`.
- The controller, source-worker, and target-worker jobs all completed
  successfully.

The Cloudflare Quick Tunnel is temporary test ingress, not a production
transport or a permanent address. This result proves a real cross-runner TCP
stream path through the controller. It does not yet provide a transparent
virtual IP subnet, generic port forwarding, RDMA, or a four-node Slurm cluster.

Next steps:
1. Extend the controller/worker registry to four nodes and test simultaneous
   streams with bounded per-worker and global quotas.
2. Add stable MatrixFlow virtual worker addresses and a TCP port policy suitable
   for Slurm control and job-step traffic.
3. Verify bidirectional reachability for every required Slurm port before
   deploying one shared four-node Slurm cluster.
