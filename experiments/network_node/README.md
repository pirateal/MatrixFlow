# MatrixFlow Network Node v0.1

This is the first executable network-node prototype, not a VPN wrapper.

## Current scope
- The node initiates an outbound TCP connection to a controller. This is deliberate: hosted runners often do not accept unsolicited inbound connections.
- TLS protects the transport; a challenge-response HMAC authenticates the node.
- The controller can send bounded protocol operations: ping, inventory, and FP4 vector-add tasks. The node never executes arbitrary shell commands.
- FP4 cells are packed two per byte; the task returns a SHA-256 digest and carry count.
- The node retries the outbound connection after transport failures.

## Run locally
Create a temporary test certificate, then:
```bash
python -m unittest -v
python integration_test.py
```
The integration test starts a TLS controller and a node on loopback, authenticates, exchanges messages in both directions, sends a 257-cell FP4 task, checks the packed result and digest, and shuts down cleanly.

## Deployment shape
Run the controller on a reachable host with a DNS name and trusted TLS certificate. Start the node with that host, its CA certificate, a unique node ID, and a high-entropy shared token. Keep the token out of source control. The hosted runner's egress IP is not assumed to be a stable inbound endpoint.

## Explicit limitations
v0.1 proves a secure reverse control channel and remote computation dispatch. It does **not** yet implement arbitrary IP forwarding, SOCKS, NAT, WireGuard, multi-node scheduling, or a production relay. Those are subsequent layers. The next network milestone is a policy-limited TCP stream-forwarding task over the authenticated channel, followed by multi-node task scheduling. Do not expose this prototype as a public gateway until authorization, rate limits, destination allowlists, audit logs, and operational controls are added.
