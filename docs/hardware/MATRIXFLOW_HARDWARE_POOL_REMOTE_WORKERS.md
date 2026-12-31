# MatrixFlow Hardware Pool — Remote Worker Qualification

**Branch:** matrixflow-hardware-pool-remote-v2  
**Status:** remote adapter and qualification workflow committed; hosted run in progress.

## Architecture

This stage reuses MatrixFlow's established reverse TCP bridge, pinned TLS,
per-run worker proof-of-possession, controller route allowlist, virtual worker
addresses and multiplexed streams. It does not create a second network or
require Tailscale.

Each runner starts a local WorkerRuntime service bound only to loopback. The
controller exposes exactly one virtual service port (19392) named
fp4-worker. A peer opens a virtual route to the other worker; the controller
forwards the stream over the target worker's authenticated reverse link. The
target service accepts one bounded JSON task frame (maximum 64 KiB), runs the
allowlisted fp4.vector_add capability and returns a bounded result.

Both workers originate a task to the other worker. Each source independently
checks all 257 output cells, packed nibble bytes and SHA-256 digest, then sends
a report to the controller. The controller requires two distinct successful
reports before the run passes.

## Security limits

- Existing per-run GitHub token proof-of-possession and repository/run identity.
- Workers pin the ephemeral controller TLS certificate fingerprint.
- Only fp4-worker is exposed; its listener binds to 127.0.0.1.
- No arbitrary shell, Python, filesystem, public worker port or generic proxy.
- Task frame limit 64 KiB; FP4 vector limit 65,536 cells.
- Controller routes only the two configured peer directions.
- Controller requires two non-duplicate result reports.

## Qualification

Workflow .github/workflows/matrixflow-hardware-pool-remote.yml:
1. Runs worker unit tests and a local two-worker TLS bridge integration test.
2. Records inventory and runs unit tests on Ubuntu x86-64 and ARM64.
3. On manual dispatch or a [remote-pool] push, starts a controller runner,
   temporary Cloudflare Quick Tunnel ingress and two independent worker runners.
4. Both remote workers exchange real FP4 tasks over authenticated,
   controller-routed multiplexed connections and verify exact results.

Cloudflare Quick Tunnel is temporary test ingress, not a permanent pool
endpoint. Passing this run qualifies remote task transport for this test; it
does not yet provide durable queues, controller failover, automatic pool
acquisition or a long-lived worker daemon.
