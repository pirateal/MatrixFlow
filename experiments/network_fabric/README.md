# MatrixFlow Network Fabric — first executable transport proof

This experiment implements the first narrow slice of MFNF: four worker processes keep independent TCP sessions open to a coordinator relay. Worker 0 sends a 2 MiB binary payload to worker 1; the relay forwards it; worker 1 verifies SHA-256 and returns an acknowledgement.

## Run locally

```bash
python3 experiments/network_fabric/mfnf_loopback.py
```

No third-party Python packages are required. The transport uses Python asyncio TCP streams; `write()` is paired with `drain()` for backpressure.

## What a PASS proves

- Four distinct worker client sessions can register concurrently.
- The coordinator can route a worker-to-worker message while sessions remain live.
- A binary payload survives the relay byte-for-byte, verified by SHA-256.
- An acknowledgement returns over the existing worker session.
- Relay byte count and end-to-end round-trip time are measured.

## What it does not prove

This is a loopback protocol test on one machine. It does not prove Internet routing, NAT traversal, firewall penetration, TLS identity, QUIC, direct peer connectivity, or NVLink-class performance. The GitHub Actions job runs the same test on one hosted VM; it is a CI repeatability check, not a multi-VM network test.

## Next deployment step

Run this relay on a publicly reachable host with TLS and short-lived per-run worker credentials. Each GitHub-hosted worker initiates an outbound connection to that endpoint; no inbound port on the workers is required. Then run the same four clients as separate GitHub jobs. Only after relay operation is measured should direct QUIC peer paths and path-upgrade logic be added.

Never expose this unauthenticated loopback server to the public Internet.
