# MatrixFlow Cloudflare Bidirectional Communication Fabric

Status: implementation scaffold committed; deployment and live runner validation require Cloudflare account setup.

## Objective

Provide reliable bidirectional communication between independent GitHub-hosted runners even when inbound connections to either runner are blocked. Each runner initiates an outbound secure WebSocket (WSS) connection to a Cloudflare Durable Object. The Durable Object routes binary frames between connected peers.

This is a relay path, not a direct TCP connection and not RDMA. The transport must be measured and labelled accurately.

## Why this design

The existing direct TCP probe demonstrated that an outbound listener on one GitHub-hosted runner was not reachable from its peer. Both runners can generally make outbound HTTPS/WSS connections. The relay reverses the connection problem: both endpoints dial outward, and the relay joins their logical channels.

The Durable Object provides a single coordination point for a room. It tracks connected WebSockets and routes frames by peer ID. This first implementation uses one Durable Object instance for the MatrixFlow relay room.

## Components

- `worker.js`: Cloudflare Worker entrypoint and `MatrixFlowRelay` Durable Object.
- `wrangler.toml`: Durable Object binding and SQLite-backed class migration.
- `client.py`: Python asynchronous WebSocket client and binary integrity probe.
- `.github/workflows/matrixflow-cloudflare-bidirectional.yml`: two independent GitHub-hosted jobs, one per peer.

## Wire format

A binary WebSocket message contains:

1. UTF-8 JSON routing header.
2. One newline byte separator.
3. Raw binary payload.

Header fields: `from`, `to`, `type`, `id`, `bytes`, and `sha256`.

The relay validates that `from` matches the authenticated connection's registered peer ID and routes to the target peer. The receiving client checks sender, recipient, payload length and SHA-256.

The relay token is shared by both peers for this prototype. Use a high-entropy token stored only as the Cloudflare Worker secret `RELAY_TOKEN` and GitHub Actions repository secret `MF_RELAY_TOKEN`. The deployed Worker URL is stored as repository secret `MF_RELAY_URL`. Do not put credentials in source, workflow inputs, artifacts or logs.

## Deployment

Prerequisites: a Cloudflare account with Workers and Durable Objects enabled, and a local Wrangler installation authenticated to that account.

From `experiments/cloudflare_relay`:

```sh
npx wrangler secret put RELAY_TOKEN
npx wrangler deploy
```

Generate a cryptographically random token (at least 32 random bytes). Store the same value as the GitHub Actions repository secret `MF_RELAY_TOKEN`. Set `MF_RELAY_URL` to the deployed Worker origin, for example `https://matrixflow-relay.<account-subdomain>.workers.dev` (no `/connect` suffix).

Cloudflare account configuration and secret values are intentionally not committed to the repository.

## Run

After deployment and adding both GitHub repository secrets, open Actions → MatrixFlow Cloudflare Bidirectional Relay Probe → Run workflow. Start with 1 MiB. Increase payload size only after correctness passes.

The workflow starts two independent Ubuntu GitHub runners concurrently. Both connect outbound to the relay, wait for the other peer to register, send a binary payload, and verify the payload received from the other runner.

## Pass criteria

- Two distinct GitHub-hosted runner jobs connect to the same relay.
- Both receive peer registration notification.
- A sends a binary frame to B and B sends a binary frame to A.
- Both payloads pass byte-count and SHA-256 verification.
- Neither direction requires an inbound listener on a GitHub runner.
- Logs identify the transport as Cloudflare-relayed WSS, never direct TCP.

## Known prototype limits

- One relay room / Durable Object instance; not yet a multi-room fabric.
- Shared bearer token; production should use per-runner short-lived signed credentials and room authorization.
- No reconnect/resume, durable queues, acknowledgements, replay protection, per-direction credits, or congestion controller yet.
- Base WebSocket relay limits and Cloudflare plan quotas apply. Test large payloads gradually.
- The first test exchanges one payload in each direction; it proves bidirectional delivery but is not yet a simultaneous sustained full-duplex throughput benchmark.
- A relay can become a throughput and latency bottleneck. Compare it with the existing TCP/Pinggy path using identical workloads.

## Next engineering steps

1. Deploy and run the two-runner probe.
2. Add simultaneous streaming in both directions and independent directional byte counters.
3. Add sequence numbers, acknowledgements, bounded queues and backpressure.
4. Add reconnect and resumable transfer semantics.
5. Extend to four peers and measure star/ring routing.
6. Integrate the transport adapter with MatrixFlow's existing framed FP4 transport and adaptive directional credit controller.
7. Investigate Cloudflare Mesh and TCP proxy alternatives separately; do not conflate them with the WebSocket relay.
