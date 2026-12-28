# MFNF stable WSS endpoint plan

## Current status

The separate-hosted-runner artifact pipeline is the verified fallback:
1. Coordinator creates and leases the tile.
2. A separate GitHub-hosted runner receives the task and computes it.
3. Coordinator state is restored, the result is committed, and the result is independently verified.

The live WSS experiment is **not yet verified**. In run `52346931039`, the worker failed during hostname resolution. Both Cloudflare DNS-over-HTTPS and Google DNS-over-HTTPS returned NXDOMAIN for the generated `trycloudflare.com` hostname. The failure occurred before TCP, TLS, WebSocket upgrade, HMAC registration, or tile dispatch. This is not evidence of a bug in the tile protocol.

## Decision

Do not keep retrying randomly generated Quick Tunnel hostnames as the primary route. Quick Tunnels are useful for disposable demonstrations, but the observed hostname did not have a public DNS record when the worker tried to resolve it.

The next live-network test should use a stable, explicitly configured endpoint. Keep the artifact pipeline enabled as the baseline and fallback.

## Endpoint choices

### A. Cloudflare Named Tunnel — preferred GitHub Actions experiment

Prerequisites:
- A domain already configured in a Cloudflare account.
- A named tunnel and a stable DNS hostname routed to that tunnel.
- A tunnel token stored as a GitHub Actions secret, e.g. `MFNF_CLOUDFLARED_TUNNEL_TOKEN`.
- The stable WSS hostname stored as a repository variable, e.g. `MFNF_WSS_HOST`.
- A separate random MFNF application secret stored as a GitHub Actions secret, e.g. `MFNF_WSS_SHARED_SECRET`.

Coordinator job:
- Start the local coordinator on loopback only.
- Run `cloudflared tunnel run --token "$MFNF_CLOUDFLARED_TUNNEL_TOKEN"`.
- Do not publish the application secret in an artifact, job output, URL, or log.
- Confirm the configured hostname resolves from the coordinator runner before advertising readiness.

Worker job:
- Read the stable hostname from the repository variable.
- Resolve it from the worker runner before attempting the WSS handshake.
- Connect outbound over WSS and authenticate with the shared application secret.
- Use bounded retries for transient TCP/TLS failures, but fail fast on NXDOMAIN.

Security:
- The tunnel provides encrypted transport to Cloudflare's edge; Cloudflare terminates the public TLS connection before forwarding to the coordinator. Do not describe this as end-to-end TLS between worker and coordinator.
- Retain MFNF HMAC registration because it authenticates the worker at the application layer.
- Keep the coordinator listener bound to loopback.
- Keep the tunnel token and MFNF shared secret out of artifacts and logs.
- A production deployment should consider Cloudflare Access service authentication in addition to MFNF HMAC.

### B. Persistent coordinator host

Run the coordinator on a stable Linux host with a DNS name and TLS certificate. Workers connect outbound to it. This is the cleanest route for long-lived sessions and later throughput tests, but requires an always-on host and operational ownership.

### C. Tailscale/Funnel or another authenticated relay

Potential alternative where a stable public endpoint is available. It still requires account-level setup and secrets. Evaluate only after confirming the required service and plan expose a stable inbound endpoint to external GitHub-hosted runners.

## Required acceptance test

A live WSS milestone is complete only when all of the following occur in one run:
1. Coordinator creates and leases a tile in its durable SQLite queue.
2. A distinct GitHub-hosted worker runner resolves the configured stable hostname.
3. Worker establishes WSS and completes MFNF HMAC registration.
4. Worker receives the tile over that live connection and returns the result over the same connection.
5. Coordinator commits the result using its coordinator-local lease token.
6. Coordinator independently recomputes/verifies the result and reports `"verified": true`.
7. Logs show the endpoint hostname and transport, but no tunnel token or shared secret.

The expected 2×2 INT4 result for the current fixture is `[19, 20, 43, 46]`.

## Measurement after correctness

Do not benchmark throughput until the acceptance test passes. Then measure connection setup time, task round-trip latency, payload sizes, sustained bytes/sec, reconnect behaviour, and coordinator CPU. Keep the artifact pipeline result alongside the live WSS result as a comparison, not as evidence of live socket communication.
