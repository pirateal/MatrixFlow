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
