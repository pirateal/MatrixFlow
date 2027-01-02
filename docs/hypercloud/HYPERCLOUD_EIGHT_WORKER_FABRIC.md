# HyperCloud Eight-Worker Network and VM Integration Plan

**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Status:** eight-worker authenticated routed TCP qualification passed; VM guest-network integration remains next  
**Scope:** internal networking first; no public VM ingress

## Why this is the next step

HyperCloud already has:
- a single HardwarePool worker registry and durable task leases;
- authenticated outbound reverse links and a TCP multiplexer;
- a user-space routed-device abstraction with stable virtual worker addresses and an explicit service-port allowlist;
- a typed QEMU microVM profile and worker-local VM manager;
- a durable controller-to-worker VM command queue;
- stopped-VM checkpointing and verified checkpoint replication.

The missing integration boundary is guest networking. The existing QEMU profile intentionally specifies `network=none`; do not silently enable a NIC or bridge guests onto the host network.

## Eight-worker authenticated fabric qualification

Workflow: `.github/workflows/matrixflow-hypercloud-eight-worker-fabric.yml`

The workflow starts:
- four Ubuntu 24.04 x86-64 runners;
- four Ubuntu 24.04 ARM64 runners;
- one ephemeral controller with a run-scoped TLS certificate and temporary Cloudflare Quick Tunnel ingress;
- eight independently authenticated worker sessions using the existing `reverse_tcp_bridge.py` protocol.

Each worker is assigned a stable virtual address in `10.254.0.0/24`. Workers are paired across architectures and exchange two concurrent TCP streams through the controller's authenticated MuxTunnel. The existing worker-side echo service returns the transformed payload; the source verifies exact bytes and SHA-256. The controller requires all 16 stream reports before it succeeds.

This is a qualification of routed TCP service connectivity through the relay. It is not a direct peer-to-peer link, a kernel TUN/IP overlay, a VM guest network, or a shared-memory fabric. The workflow's measured transfer is bounded to the existing bridge test payload; do not report it as the aggregate bandwidth of all possible worker pairs.


### Qualification result — PASS

The corrected workflow passed as [run 53267390815](https://github.com/pirateal/MatrixFlow/actions/runs/53267390815): preflight, controller and all eight worker jobs succeeded. All eight worker identities authenticated in one run, all eight cross-architecture routes opened, and all 16 streams returned the exact expected transformed payload with SHA-256 verification. Each stream returned 262,179 bytes; total application payload verified was 4,194,864 bytes (approximately 4 MiB).

The first attempt exposed an authorization integration mismatch: the existing GitHub-token validator requires worker job names beginning with `workers (`, while the initial workflow used a different matrix job name. The workflow job name was corrected to include the required prefix. The corrected run authenticated all eight workers successfully.

This run proves an eight-worker, cross-architecture, controller-relayed TCP fabric. It does not prove direct peer-to-peer transport or guest VM networking.

### Bandwidth instrumentation and current measurement state

The bridge now records request bytes, verified response bytes and per-stream elapsed time. The controller measures wall time from the first routed stream opening to the final report and calculates aggregate application goodput as request plus response bytes divided by that wall time. This measures the controller-relayed path, including the temporary Cloudflare tunnel and MuxTunnel overhead; it is not a physical NIC line-rate measurement.

The local four-worker preflight measured 16,777,808 application bytes in 2.035165 seconds, or 7.862 MiB/s. This is a same-runner local integration baseline, **not** the bandwidth between independent cloud runners.

The next independent eight-worker, one-MiB-per-stream bandwidth run is queued as [run 53268208831](https://github.com/pirateal/MatrixFlow/actions/runs/53268208831). Its result must be read from the controller's `REMOTE_TCP_ROUTE_BANDWIDTH` record before reporting an eight-worker network bandwidth figure. Until then, the only verified remote result is connectivity and payload integrity, not a sustained bandwidth number.

## VM networking integration design

Use the existing routed-device and MuxTunnel path. Do not introduce a second worker registry, a second controller, Tailscale, or an unrestricted public listener.

### Required control/data path

1. The VM controller queues a typed VM operation in the existing HardwarePool database.
2. The authenticated worker session identifies the owning worker. Request JSON must never select or spoof the worker identity.
3. The worker-local VM manager starts/stops a guest using the existing allowlisted QEMU profile.
4. A future guest-network profile must be explicit and versioned. Default remains `network=none`.
5. A worker-side guest service adapter binds a VM identity to a fixed allowlisted guest service and a worker-local forwarding endpoint.
6. The routed-device registry maps a worker virtual address plus a named service port to that authenticated worker.
7. MuxTunnel carries the stream to the destination worker. The destination worker forwards only to the configured guest service endpoint.
8. VM stop, worker lease loss, or VM inventory reconciliation must revoke the route and close existing streams.

### Security constraints

- No host bridge to the public runner interface.
- No arbitrary guest-to-host port forwarding.
- No caller-supplied host paths, QEMU flags, shell strings, or arbitrary destination ports.
- Guest service bindings must be created only from controller-authorized VM inventory and worker-local VM ownership.
- Enforce per-VM service allowlists, connection limits, byte limits, idle timeouts and audit events.
- Route leases must be tied to the current authenticated worker session and expire on disconnect.
- Keep VM ingress private; Cloudflare exposure is a later, separate operator-approved stage.
- A worker heartbeat timeout is not proof that a VM has stopped. Preserve existing fencing and restore safeguards.

## Follow-on implementation sequence

1. **Qualify the eight-worker fabric.** Confirm all eight sessions authenticate, all 16 cross-architecture streams complete, and every digest is exact.
2. **Add guest-network profile tests.** Define a typed profile and reject unknown network modes, arbitrary forwarding rules and host interfaces. Default to no networking.
3. **Implement worker-local guest service binding.** Bind an explicitly declared guest TCP service to a fixed local endpoint and prove teardown/revocation.
4. **Connect routed-device service routing.** Use the existing `VirtualPortRegistry`, `MatrixFlowRoutedDevice` and `ReverseLinkMuxAdapter`; verify that only registered services route.
5. **Boot two disposable guests on separate runners.** Use same-architecture first, then x86-64-to-ARM64 worker pairs with architecture-matched guests. Verify guest-to-guest application payloads and SHA-256.
6. **Measure network performance.** Record per-stream elapsed time, payload size, RTT, retransmission/error counts and aggregate throughput under simultaneous traffic. Separate controller-relayed results from any direct path.
7. **Persist and recover VM state.** Use the existing stopped-VM checkpoint and replica restore path. Require a positive source fence before restoring after worker loss.
8. **Expose operator controls.** Show worker routes, VM service bindings, health and traffic in the existing dashboard. Keep external ingress disabled until authentication, authorization, rate limits and audit are qualified.

## Resource and persistence boundary

The eight-runner memory qualification (workflow run [53265813955](https://github.com/pirateal/MatrixFlow/actions/runs/53265813955)) verified 8 GiB page-touched and page-verified on each of four x86-64 and four ARM64 hosted runners, for 64 GiB aggregate resident allocations during the test. Those were separate ephemeral job VMs. This is not a persistent 64 GiB pool, shared address space, VM RAM backing store, or proof of network bandwidth.

The VM lifecycle and disk-checkpoint features remain worker-local while a VM is running. A stopped VM disk can be exported as a verified content-addressed artifact and replicated; this is not a shared writable block device and must not be presented as live shared storage.

## Acceptance criteria

- Eight authenticated worker identities online in one workflow run.
- Sixteen cross-architecture stream reports received and verified.
- No arbitrary host/port or shell execution path introduced.
- Worker/session expiry removes route eligibility.
- Guest network remains disabled by default.
- Guest service routing is only enabled by explicit typed policy.
- A two-guest integration test proves application-level bidirectional transfer.
- Performance reports distinguish per-link throughput, aggregate throughput and relay overhead.
- All VM, routed-device, storage, lease and security regression suites pass on x86-64 and ARM64.
