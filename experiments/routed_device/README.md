# MatrixFlow routed device v1

## Purpose

Build the first reusable routed-device layer on top of existing MatrixFlow
networking. This is intentionally an integration layer, not a replacement for
MuxTunnel, reverse TCP bridge, TLS authentication, OIDC identity, UDP probes,
or the existing virtual port registry.

## Implemented in this stage

- Stable virtual IPv4 addresses for a fixed worker membership.
- Registration tied to an already-authenticated transport principal and the
  current GitHub Actions run ID.
- Per-worker renewable leases and expiry.
- Explicit TCP service-port policy; unknown workers and ports fail closed.
- A transport selector with preference order direct peer, MuxTunnel/reverse
  link, then HTTPS relay.
- A transport adapter interface so existing transport implementations can be
  connected without coupling application code to transport details.
- A four-worker Farm A/Farm B routing test with identity, lease, policy and
  failover checks.

## Address plan

The test uses 10.64.0.0/24 and four stable worker addresses allocated by the
existing VirtualPortRegistry. Addresses are deterministic for the ordered
membership list; production membership will require a persistent allocator
and conflict detection before worker churn is supported.

## Security boundary

The routed device accepts a worker identity only when the caller supplies the
identity established by the authenticated transport. It does not authenticate
TLS itself, accept arbitrary packets, forward arbitrary IP traffic, or expose
a public gateway. Only named, explicitly allowlisted TCP services are routed.
Transport failure is fail-closed when all configured paths are unavailable.

## Validation

Run:

```bash
python -m py_compile experiments/network_node/routed_device.py
python experiments/network_node/routed_device_test.py
python experiments/network_node/virtual_port_map_test.py
python experiments/network_node/tcp_mux_test.py
```

This first stage validates the routing control plane and transport selection
contract. It does not claim that the four GitHub runners have a live cross-runner
data path. The next stage binds the MuxTunnel adapter to the existing
reverse_tcp_bridge worker sessions and runs a four-runner cross-farm stream
test. Direct UDP remains an opportunistic path; the reverse link is the
reliable fallback. Cloudflare ingress remains outside this stage.

## Existing reverse-link integration

`ReverseLinkMuxAdapter` now converts the routed-device service open into the
existing `kind=vport` MuxTunnel frame. The existing
`BridgeController.route_open` resolves that virtual address and service port
through `VirtualPortRegistry`, then opens the named service over the target
worker's already-authenticated reverse link. This reuses the established
reverse-TLS/MuxTunnel implementation rather than introducing a second relay.

The four-worker integration test starts four independent authenticated worker
sessions (two logical farms, x86/ARM roles), allocates virtual addresses in
`10.64.0.0/24`, and routes two concurrent streams in both directions for each
paired worker. Eight streams total are verified byte-for-byte and by SHA-256.
The same integration is executed independently on Ubuntu x86-64 and ARM64
hosted runners by `.github/workflows/matrixflow-routed-device.yml`.

This is a real four-session MuxTunnel/controller data-plane integration inside
each runner VM, but the four test worker sessions are local processes. It is
not yet a claim that four separate GitHub runner VMs have formed one live
network. The next remote stage needs an internal reachable controller relay;
Cloudflare public ingress remains deferred.

## Remote four-runner data-plane qualification

GitHub Actions run
[53119813775](https://github.com/pirateal/MatrixFlow/actions/runs/53119813775)
completed successfully on four separate hosted runner VMs:

| Worker | Hosted architecture | Peer |
|---|---|---|
| farm-a-x86 | Ubuntu x86-64 | farm-b-x86 |
| farm-a-arm | Ubuntu ARM64 | farm-b-arm |
| farm-b-x86 | Ubuntu x86-64 | farm-a-x86 |
| farm-b-arm | Ubuntu ARM64 | farm-a-arm |

All four independently authenticated worker jobs passed. The controller recorded
eight routed stream reports: two in each direction for each paired worker.
Every response was 262,181 bytes and matched its expected transformed payload
and SHA-256 digest. The controller's logs recorded all eight virtual-port
opens and all eight reports; the complete workflow and all five execution jobs
finished successfully.

This is the first demonstrated cross-runner routed data plane for this branch.
The worker VMs were genuinely separate GitHub-hosted runners. Their connections
were outbound TLS-pinned WebSocket reverse links to one temporary controller;
the controller relayed the streams between worker sessions. The temporary
Cloudflare Quick Tunnel was created only as a short-lived CI ingress so hosted
runners could reach that controller. It is not a production Cloudflare
deployment, persistent endpoint, or public MatrixFlow service.

The experiment validates authenticated identity checks, run/job authorization,
the shared virtual-address registry, route allowlists, controller-mediated
cross-farm stream forwarding, bidirectional payload integrity, and clean worker
completion. It does **not** validate direct UDP peer paths, kernel TUN routing,
independent controller failover, or traffic that bypasses the relay. Those
remain separate qualification stages.

A subsequent run on commit `ef3fa2c` includes explicit routed-device session
cleanup on worker disconnect and controller shutdown; its workflow is tracked
separately from the initial passing data-plane result.
