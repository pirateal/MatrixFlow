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

## Remote transport results — verified 2026-12-28

Two separate GitHub Actions experiments now exercise the outbound reverse-link fabric through a temporary Cloudflare WebSocket ingress.

**Two remote peers, bidirectional:**
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52229654862
- One controller runner and two independent worker runners.
- Both workers authenticate, expose a local TCP service, and originate streams to the other worker.
- Two simultaneous streams per direction; four streams total.
- Each stream returned 262,180 bytes with byte-for-byte and SHA-256 verification.
- All three jobs (controller and both workers) completed successfully.

**Four remote workers, two routed pairs:**
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52229291980
- One controller runner and four independent worker runners.
- Routes: worker-01 to worker-03 and worker-02 to worker-04.
- Two simultaneous streams per source; four streams total.
- The controller authenticated all four workers and accepted all four matching reports.
- All five jobs (controller and four workers) completed successfully.

The multiplexer now dispatches inbound OPEN setup to bounded background handlers (maximum 64 concurrent OPEN setups). This is necessary because a routing callback can wait for an OK arriving on that same worker's transport; handling OPEN synchronously on the reader thread deadlocked when two peers opened in opposite directions at once.

**Transport scope:** all remote workers make outbound WSS connections to a controller endpoint. Cloudflare Quick Tunnel is the central relay for this pilot. The tests prove cross-runner TCP stream delivery through the relay, not direct runner-to-runner connectivity, a routed IP subnet, stable virtual IP addresses, RDMA, or Slurm.

## Next milestone — virtual worker addresses and bounded TCP ports

The remote reverse-link fabric is now ready for a port-mapping layer. The next prototype should give each worker a stable MatrixFlow virtual address in the controller's namespace and map only explicit port policies. The first test range should cover Slurm control and daemon traffic (6817/6818) plus a small bounded SrunPortRange; do not expose arbitrary TCP ports.

Proposed control-plane mapping:
- Virtual worker address -> authenticated worker ID.
- (virtual worker address, destination port) -> explicit permitted worker-local service.
- Worker-to-controller port map for the controller endpoint and the bounded srun listening range.
- Controller-to-worker port map for the worker's slurmd listener.
- Per-worker and global stream quotas, connection timeouts, and audit records.

Only after each configured port has passed bidirectional reachability and byte-integrity tests should we install MUNGE/Slurm and attempt one shared cluster. This port-map layer is an application-level TCP fabric; it should not be described as a general-purpose IP VPN.


## Virtual worker addresses and bounded TCP port map (implementation pilot)

The reverse-link controller now assigns deterministic controller-namespace IPv4
addresses from an explicitly ordered worker registry. The two-worker pilot uses
`10.254.0.1` for `worker-01` and `10.254.0.2` for `worker-02`.
A source opens a virtual route using only the target address and TCP port;
the controller resolves that pair to an authenticated worker and an exact
named local service. The pilot allowlists virtual TCP port `19391` as the
worker-local `echo` service.

The registry rejects unknown addresses, malformed addresses, and ports that
are not explicitly configured. It does not bind a host interface, create an
IP subnet, or forward arbitrary packets. Addresses are stable while the
configured worker ordering and subnet remain unchanged; changing the ordering
is an address-plan change.

Local checks:
```bash
python experiments/network_node/virtual_port_map_test.py
python experiments/network_node/reverse_tcp_bridge_test.py
```

The remote workflow passes each worker's virtual peer address and uses the
same authenticated WSS reverse links. The next stage is to test additional
named port policies and a four-worker address plan, then add bounded Slurm
control/daemon and job-step ports. The Slurm ports are not enabled by this
pilot. The remote virtual-address validation is launched by the commit tagged
`[remote-fabric]` and remains a short two-worker test.


## Four-worker virtual-address fabric pilot

The remote virtual-address workflow now uses four independent Ubuntu x86-64
workers and one controller. The fixed address plan is:

| Worker | Virtual address | Test peer |
|---|---|---|
| worker-01 | 10.254.0.1 | worker-02 |
| worker-02 | 10.254.0.2 | worker-01 |
| worker-03 | 10.254.0.3 | worker-04 |
| worker-04 | 10.254.0.4 | worker-03 |

Each worker originates two concurrent streams to its configured peer through
the authenticated controller relay (eight streams total). Only virtual TCP
port 19391 / named echo service is enabled in this pilot. The controller expects
eight independently reported, SHA-256-verified results.

The four-worker address plan is not yet a Slurm network. Ports 6817/6818 and
the job-step range remain disabled until we implement and test their distinct
controller/daemon directions and bounded listener policies. No arbitrary
forwarding is enabled.


## Slurm network port policy — design and unit-tested

The four-worker pilot now has a separate direction-aware policy model in
`slurm_port_policy.py`. This is an authorization/routing plan only; it does
not yet forward Slurm traffic or start a Slurm daemon.

For the first shared-cluster topology, the controller runner hosts
`slurmctld` and the `srun` client; four workers host `slurmd` and job steps.
The initial fixed ports follow SchedMD's network guide:
- TCP 6817: compute workers initiate connections to the controller's
  `slurmctld` listener.
- TCP 6818: the controller initiates connections to each worker's `slurmd`
  listener; worker-to-worker `slurmd` fanout is included in the policy.
- TCP 6820–6831: a deliberately small pilot `SrunPortRange` for job-step and
  I/O connectivity. The range contains 12 ports; it is for a small staged test,
  not a production cluster capacity recommendation.

The SchedMD network guide states that Slurm requires bidirectional IP
connectivity between cluster hosts and hosts where `srun` may run, and
describes the controller, daemon and job-step communication paths:
https://slurm.schedmd.com/network.html

The `SrunPortRange` documentation notes that one `srun` uses four listening
ports for a small job (and more for larger jobs or `--pty`):
https://slurm.schedmd.com/slurm.conf.html

The policy unit test verifies permitted directions, rejects reversed fixed
daemon-port directions, rejects unlisted ports and unknown hosts, and checks
the generated configuration fragment:

```bash
python experiments/network_node/slurm_port_policy_test.py
```

Next required work before a shared Slurm run:
1. Implement controller-originated streams to worker `slurmd` listeners.
2. Implement worker-originated streams to the controller's `slurmctld` listener.
3. Implement bounded job-step listener allocation and bidirectional I/O routing
   over the configured range.
4. Verify each route with live TCP echo/integrity tests before installing
   MUNGE and Slurm.

MUNGE credentials, Slurm UID/GID consistency, persistent daemon state and
stable `NodeAddr` values must also be configured consistently. The four
virtual worker addresses alone are not yet a transparent IP subnet.


## Current networking operations baseline

The original v0.1 notes above are historical prototype documentation. The
current internal fabric uses the authenticated reverse-link controller,
pinned inner TLS, MuxTunnel, run-scoped rendezvous, explicit route policy and
generation-based recovery. Hardware-pool control RPCs reuse this same fabric;
they do not establish a parallel network.

For the current architecture map, reconnect lifecycle, routing rules,
hosted-runner checklist, validation commands and outstanding work, see
[docs/networking/NETWORK_OPERATIONS_RUNBOOK.md](../../docs/networking/NETWORK_OPERATIONS_RUNBOOK.md).

Operational invariants:
- Ubuntu x86-64 and ARM64 workers initiate outbound sessions.
- Cloudflare is optional reachability ingress, not worker identity authority.
- No Tailscale, arbitrary shell, unrestricted proxy or public worker listener.
- Relay remains the default path; direct UDP/QUIC is experimental.
- Recovery fences and rebuilds the whole overlay generation; it is not seamless
  stream migration or controller high availability.
