# Cross-runner typed S60 graph qualification

## Purpose

Qualify execution of a serialized MatrixFlow typed-kernel graph between two **independent GitHub-hosted machines**: Ubuntu 24.04 x86-64 and Ubuntu 24.04 ARM64. Each worker sends one graph task to its peer; the peer executes the same pre-registered S60 addition graph and returns the final value and named intermediate trace.

This is a separate qualification from the local-process transport integration test. A passing hosted workflow demonstrates cross-runner execution over the existing MatrixFlow reverse-link fabric.

## Reused networking components

The hosted runner experiment reuses, without creating a second transport implementation:

- `BridgeController` from `experiments/network_node/reverse_tcp_bridge.py`
- GitHub Actions run/job identity verification and per-run HMAC challenge proof
- Pinned inner TLS using `TLSByteStream`
- `MuxTunnel` bidirectional streams
- `VirtualPortRegistry` worker/service allowlisting
- GitHub issue-comment rendezvous, bound to repository, run ID, branch, head SHA, worker roster, expiry, and TLS certificate fingerprint
- The existing `ingress_watchdog.py pinggy` raw-TCP ingress path

Cloudflare is deliberately not part of this internal-network qualification. No Tailscale or arbitrary remote shell/code execution is introduced.

## Worker protocol

Worker identities are `s60-graph-worker-a` (Ubuntu x86-64) and `s60-graph-worker-b` (Ubuntu ARM64). Each runner hosts a loopback-only graph service. Each opens one allowlisted virtual-port stream to the opposite worker, sends the canonical `matrixflow.typed-kernel-graph.v1` graph and bounded S60 operands, then validates:

- Task and executing-worker identity
- Exact S60 result bytes against independent arbitrary-precision integer arithmetic
- Kernel output intermediate
- Integer decode intermediate
- S60 re-encoding intermediate
- Trace SHA-256 and final-result SHA-256

Both directions must report PASS to the controller. The controller requires both workers to authenticate and exactly two reports before emitting `CROSS_RUNNER_AUTHENTICATED_S60_TYPED_GRAPH_PASS`.

## Security and limits

- The rendezvous is scoped to one GitHub Actions run and exact source revision.
- Worker authentication validates that the corresponding matrix job is active in the same run.
- The controller certificate fingerprint is pinned by workers; the inner TLS channel remains protected even though the ingress is a raw-TCP WebSocket relay.
- Only the registered graph service virtual port is exposed; the worker service binds to loopback.
- Graph schemas, node/edge counts, payload sizes, and RPC frames retain their existing strict bounds.
- Workers load only explicit local kernel and mapping registries. No remote code, plugins, shell commands, or arbitrary service destinations are accepted.
- The workflow uses the existing Pinggy ingress implementation; this is an experimental public relay for the controller endpoint, not a claim that the service is publicly deployed.

## Qualification interpretation

The preflight job runs the typed-graph unit tests and the existing local-process authenticated transport baseline. The controller and two worker jobs then run on separate hosted machines. The worker jobs explicitly assert `x86_64` and `aarch64` respectively.

A workflow dispatch or commit alone is not evidence of success. Record a cross-runner milestone only after the controller and both worker jobs complete successfully and the controller emits the cross-runner PASS marker. A failed or timed-out hosted run must be documented with its actual failure stage; it must not be represented as a passing distributed test.

## Run

The workflow is `.github/workflows/matrixflow-cross-runner-s60-graph.yml`. It runs on changes to the graph/network integration paths on `matrixflow-multi-architecture-kernel-v1`, or by manual dispatch.
