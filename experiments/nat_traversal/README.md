# MatrixFlow NAT Traversal Experiment

## MatrixFlow Network Reverse Controller

The reverse-connectivity architecture is now documented as the **MatrixFlow Network Reverse Controller**, a MatrixFlow project technology originated by the project owner. Its formal design record is [MATRIXFLOW_NETWORK_REVERSE_CONTROLLER.md](../network_controller/MATRIXFLOW_NETWORK_REVERSE_CONTROLLER.md).

The NAT tunnel is one transport path used by the controller prototype; it is not the invention itself. MatrixFlow defines the identity-based routing, MFC1 binary message envelope, recipient mailbox, acknowledgement/retry state machine and the hub-and-spoke transport that creates a logical bidirectional worker/user mesh without requiring inbound NAT mappings.

The live eight-worker MFC1 mesh passed in [run #51804739203](https://github.com/pirateal/MatrixFlow/actions/runs/51804739203): eight authenticated runner identities, 56 directed binary messages, 56 acknowledgements. The separate-user relay passed in [run #51804739186](https://github.com/pirateal/MatrixFlow/actions/runs/51804739186).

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


## Verified GitHub Actions result — 2026-12-25

The final reverse-tunnel test passed in GitHub Actions run
[#51791705267](https://github.com/pirateal/MatrixFlow/actions/runs/51791705267).

All four jobs completed successfully:

- `rendezvous`: created the temporary coordination issue.
- `gateway`: started the loopback HTTP service and Cloudflare Quick Tunnel, published the temporary endpoint, then stopped both processes.
- `peer`: discovered the endpoint and completed the authenticated request/response test.
- `cleanup`: deleted the temporary rendezvous comments and closed the issue.

The peer's recorded checks were:

| Check | Result |
|---|---:|
| Gateway discovery | PASS |
| External IPv4 HTTPS health check | PASS |
| HTTP response | 200 |
| Request size | 126 bytes |
| Response size | 221 bytes |
| Matching nonce returned | PASS |
| Request and reply through tunnel | PASS |
| IP family used by peer client | IPv4 |
| Temporary gateway processes stopped | PASS |
| Rendezvous comments removed | PASS |

The matching nonce is important: it shows that the request reached the service running on Worker A and that Worker A's reply returned to Worker B. This was an application-level, bidirectional round trip, not merely a successful DNS lookup or a TCP connection attempt.

### Direct-IP comparison

The corrected direct-IP probe is run
[#51790782696](https://github.com/pirateal/MatrixFlow/actions/runs/51790782696).
Worker A's local listener passed its local health check and reported public egress IP
`20.65.227.161`. Worker B attempted to connect directly to that IP on port
`8765`; the connection timed out after approximately 5 seconds
(`curl` exit code 28).

This comparison demonstrates why the tunnel is useful: the public egress IP is not automatically a routable inbound address for the runner, while an outbound-established tunnel can carry inbound application requests back to a loopback service.

### What is and is not proven

**Proven:**

- Two separate GitHub-hosted workers can exchange a request and reply through one temporary public HTTPS endpoint.
- The service can stay bound to loopback; no inbound port was opened on the worker.
- The tunnel connector's outbound connection provides the return path.
- A one-run token, bounded request size, and cleanup can be used in this proof of concept.

**Not yet proven:**

- All eight workers simultaneously connected through one gateway.
- Direct peer-to-peer TCP/UDP hole punching.
- Changes to the hosted runner's cloud NAT table, firewall, security group, or routing.
- Kubernetes deployment, persistent cluster operation, throughput, or distributed-compute speedup.
- A permanent public IP or hostname. A Quick Tunnel hostname is temporary.

Earlier, the eight-worker ring experiment
[#51790169228](https://github.com/pirateal/MatrixFlow/actions/runs/51790169228)
passed message exchange among eight independent runner environments using a GitHub API mailbox. That is separate evidence from this two-worker tunnel test; it should not be described as an eight-worker NAT-tunnel test.

See [REMOTE_COMPUTE_ARCHITECTURE.md](REMOTE_COMPUTE_ARCHITECTURE.md)
for the proposed persistent gateway and worker protocol.


## Eight-worker public tunnel cluster — verified

The later workflow
[MatrixFlow Eight-Worker NAT Tunnel Cluster](https://github.com/pirateal/MatrixFlow/actions/runs/51796182311)
passed with eight worker processes registered through one public tunnel gateway. The gateway runner hosted Worker 0 locally; seven additional GitHub runner jobs connected remotely over HTTPS. This means eight worker nodes across eight runner environments, with seven remote tunnel sessions.

The cluster performed a deterministic 1,024×1,024 INT8 matrix-vector operation:

- 1,048,576 multiply-accumulates, split into 128 rows per worker.
- 132,096 raw input bytes per worker, including its matrix slice and shared vector.
- All eight workers registered and completed.
- All input and result SHA-256 checks passed.
- Distributed output exactly matched the serial reference.
- Seven remote TLS sessions were used; each remote worker reused one TLS connection for its four HTTP requests.

See [RESULTS.md](RESULTS.md) and [PERFORMANCE_ANALYSIS.md](PERFORMANCE_ANALYSIS.md) for the recorded measurements and limitations.


## Authentication hardening — OIDC implementation

The eight-worker workflow has been changed to remove the shared bearer token from the public rendezvous comment. Each GitHub Actions job requests its own OIDC JWT for the `mfrc-matrixflow` audience. The gateway verifies the RS256 signature using GitHub's published JWKS and checks repository name/ID, branch, workflow reference, run ID, runner environment, event, issuer and audience.

Pinned verifier dependency: `PyJWT[crypto]==2.15.1`.

Offline verifier and protocol tests passed in [unit run #51798660185](https://github.com/pirateal/MatrixFlow/actions/runs/51798660185), including invalid-signature and claim-rejection tests. The first full eight-worker run using OIDC is [queued as #51798769396](https://github.com/pirateal/MatrixFlow/actions/runs/51798769396); live gateway authentication is not marked verified until that run completes.
