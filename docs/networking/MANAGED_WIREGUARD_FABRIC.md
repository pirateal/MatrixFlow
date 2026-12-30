# MatrixFlow managed WireGuard fabric — first control-plane milestone

**Branch:** `matrixflow-managed-wireguard-fabric-v1`  
**Scope:** durable control-plane registry and configuration compiler; no public ingress is enabled.

## What is implemented

`experiments/network_node/wireguard_controller.py` provides:

- SQLite WAL-backed worker registry.
- Stable overlay IPv4 allocation from `10.240.0.0/24` (`10.240.0.1` reserved for the router).
- Explicit `primary` and `standby` roles; router is not accepted as a worker role.
- WireGuard public-key validation and duplicate-key rejection.
- Idempotent registration.
- Monotonic generation fencing on identity/role changes and deactivation.
- Generation-checked heartbeats, preventing stale sessions from refreshing a rotated identity.
- Router peer-fragment generation with one `/32` AllowedIP per worker.
- Worker configuration generation using a supplied router public key and endpoint.
- Primary-only route rendering, while retaining standby peers as warm-connected peers when requested.

The control plane stores public keys only. Worker private keys remain on their respective hosts and are never uploaded to the registry. The renderer does not write or apply kernel configuration automatically.

## Initial eight-worker layout

| Slot | Role | Overlay allocation |
|---|---|---|
| worker-01 … worker-04 | primary | first four worker addresses |
| worker-05 … worker-08 | warm standby | next four worker addresses |

The exact addresses are allocated transactionally and are stable across re-registration. The table above describes role grouping, not a hard-coded identity-to-IP mapping.

## Test coverage

GitHub Actions runs on Ubuntu x86-64 and ARM64:

1. Python compile checks.
2. SQLite registration, idempotency and address uniqueness.
3. Duplicate identity/key rejection.
4. Key rotation and stale-generation rejection.
5. Heartbeat and deactivation fencing.
6. Router peer config and primary-only route policy.
7. Eight-node 4-primary/4-standby registration and peer compilation.

## Important boundary

This is a control-plane foundation, not yet a deployed remote router. It does not create a public endpoint, open firewall ports, configure a hosted runner as an Internet router, or claim cross-runner packet delivery. A reachable UDP endpoint is still required for the WireGuard data plane. Once that endpoint is approved and available, the next stage is to add a least-privilege Linux adapter that applies reconciled peer state, then qualify all eight workers against it.

The existing TLS/Mux reverse-link fabric remains the fallback path. Cloudflare and other public ingress providers remain disabled.
