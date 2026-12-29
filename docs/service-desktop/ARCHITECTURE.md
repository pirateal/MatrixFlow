# MatrixFlow Service Desktop Architecture

## Logical request path

```
Operator browser
  -> Cloudflare Access (existing managed domain)
  -> named Cloudflare Tunnel
  -> controller browser gateway
  -> authenticated operator API
  -> controller services + PostgreSQL
  -> MatrixFlow authenticated worker fabric
  -> registered worker service
```

The browser gateway and worker ingress are separate endpoints and trust domains. The browser gateway serves the UI and same-origin API. Worker connections use the existing MatrixFlow worker protocol and private overlay. The browser never receives worker credentials or arbitrary worker addresses.

## Controller pair

- **Primary:** sole writer for controller state.
- **Warm standby:** receives/maintains the recovery copy and health state; read-only until a fenced promotion.
- **Fencing:** a monotonically increasing controller generation and exclusive lease prevent split-brain writes.
- **Stage 1:** documents the topology and validates the single-controller application foundation; it does not yet persist standby identity or implement replication/promotion.
- **Later qualification:** replication lag, backup restore, lease expiry, fencing, promotion, failback and recovery-point tests.

## Persistence

PostgreSQL is the authoritative metadata and state database. Stage 1 uses Alembic migrations. Shared files initially reside on persistent controller storage under a dedicated data directory, outside the container image and Git working tree. File metadata records owner, logical location, size, content hash, access policy and lifecycle.

Worker local storage is temporary scratch by default. Job artifacts are uploaded to controller storage before the worker is drained or destroyed.

## Worker lifecycle

1. Operator creates/rotates an enrollment credential outside the worker image.
2. Worker presents a scoped enrollment credential over an authenticated connection.
3. Controller registers the stable worker ID and capability inventory.
4. Worker receives a unique renewable identity/session credential in the later enrollment protocol.
5. Worker heartbeats update last-seen and health.
6. On disconnect, controller marks the record stale/offline after the configured timeout.
7. Rejoin increments connection generation; stale sessions cannot dispatch work.

Stage 1 exposes the enrollment API and tests the trust boundary. Production per-worker certificate/credential issuance and full heartbeat/reconnect are Stage 2.

## API boundaries

- `/healthz`: unauthenticated liveness only; no sensitive data.
- `/api/v1/session`: current operator session state and CSRF token.
- `/api/v1/auth/login`, `/logout`: operator session lifecycle.
- `/api/v1/workers`: authenticated operator read of registered worker inventory.
- `/api/v1/workers/enroll`: worker enrollment using a bootstrap credential; not exposed as a public unauthenticated route and later moved behind the worker ingress.

No generic command endpoint, arbitrary proxy, unrestricted file API or raw model endpoint is part of Stage 1.

## Browser and Cloudflare boundary

The browser UI and operator API are same-origin. Cloudflare Access authenticates the operator at the edge. The application still validates its own session and role. The tunnel routes only to the browser gateway. The worker fabric remains separate; do not route the public browser through the TUN as a general-purpose network client.

## Failure behaviour

- Browser/API restart does not delete PostgreSQL state.
- Worker loss does not stop the controller or erase tasks.
- Primary controller loss does not trigger standby writes until fencing is confirmed.
- Cloudflare edge loss does not invalidate worker-to-controller authentication; worker sessions reconnect independently.
- A stale telemetry sample is visibly stale, never rendered as live.
