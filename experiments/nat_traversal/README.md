# MatrixFlow NAT Traversal Experiment

## Why this exists

The GitHub-hosted workers have outbound internet access, but the public egress IP observed by a remote service is not automatically an inbound address mapped to the worker. A direct connection to a listener on that egress IP timed out in the previous probe.

A hosted runner does not give this experiment control of the cloud provider's NAT table, security groups, or inbound firewall. We therefore test **reverse connectivity**: the worker opens an outbound encrypted tunnel to a public edge, and incoming HTTPS requests are carried back over that established tunnel.

## Current proof of concept

The workflow `.github/workflows/matrixflow-nat-traversal.yml` uses a Cloudflare Quick Tunnel:

1. Worker A starts `tunnel_server.py` on loopback only.
2. Worker A starts `cloudflared tunnel --url http://127.0.0.1:8765`. The connector establishes outbound connections and obtains a temporary HTTPS hostname.
3. The temporary URL and a random one-run access token are placed in a short-lived GitHub issue comment so Worker B can discover the endpoint.
4. Worker B sends a small authenticated HTTPS POST through the public hostname.
5. Worker A's local service returns a nonce-bearing response through the tunnel. Worker B validates the echoed nonce and response.
6. Cleanup deletes the temporary mailbox comments and closes the issue.

The issue comment is a temporary rendezvous channel, not the data path. The actual request and response travel through the tunnel. The helper server exposes only one bounded echo endpoint, binds to loopback, limits request bodies to 4 KiB, and does not execute commands or proxy arbitrary destinations.

## NAT interpretation

This is **not custom NAT configuration or peer-to-peer hole punching**. It is an outbound reverse tunnel / relay pattern that works even when the worker cannot accept unsolicited inbound connections. It proves request-and-response reachability through a single public HTTPS endpoint.

For a real MatrixFlow cluster, the next layer should be a persistent gateway with a stable hostname. Workers maintain authenticated outbound sessions to it; the gateway maps worker IDs to those sessions and forwards task frames. A single worker's public Quick Tunnel is only a temporary experiment endpoint.

## Limits

- Quick Tunnel hostnames are random and change when the tunnel is restarted.
- Quick Tunnels are intended for development/testing and have no uptime guarantee.
- Anyone who obtains a Quick Tunnel URL can reach the exposed origin; this probe adds a random one-run token and deletes its rendezvous comment during cleanup.
- This HTTP round trip is not a benchmark of throughput, latency under load, or eight-worker scheduling.
- A production deployment should use a named tunnel or a gateway on infrastructure with a stable address, strong authentication, rate limits, and explicit worker authorization.

## Running locally

Start the bounded origin:

```bash
python3 experiments/nat_traversal/tunnel_server.py --token "<random-long-token>"
```

Then expose loopback with Cloudflare Quick Tunnel:

```bash
cloudflared tunnel --url http://127.0.0.1:8765
```

From another machine, use the generated HTTPS URL and token:

```bash
python3 experiments/nat_traversal/tunnel_client.py \
  --url "https://<generated-host>.trycloudflare.com" \
  --token "<random-long-token>" \
  --worker "cpu-1"
```
