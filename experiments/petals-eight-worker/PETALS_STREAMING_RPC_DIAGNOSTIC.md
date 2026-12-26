# Petals Streaming RPC Diagnostic — 2026-12-26

## Current state

The MatrixFlow runner network and Petals model discovery are separate layers. Keep their results separate.

### Verified runner-network results

- [MVTCP cross-runner TCP stream #51894556270](https://github.com/pirateal/MatrixFlow/actions/runs/51894556270): completed successfully.
- [MVTCP cross-runner Linux TUN relay #51894803379](https://github.com/pirateal/MatrixFlow/actions/runs/51894803379): gateway, Alice and Bob completed successfully, including cleanup.
- [Network Controller Protocol Tests #51895482299](https://github.com/pirateal/MatrixFlow/actions/runs/51895482299): completed successfully.
- These establish working TCP/TUN and controller tests on separate GitHub-hosted runners. They do not establish that Petals' own Hivemind stream RPC works over the chosen libp2p route.

### Petals single-worker isolation

Run: [#51894792770](https://github.com/pirateal/MatrixFlow/actions/runs/51894792770)  
Commit: `03e9c72d2bce9a86195961eae8da88a7092fdcc6`

Observed:
- The CPU worker announced and loaded all 24 BLOOM-560M blocks.
- The client discovered 24/24 blocks on one worker.
- The normal distributed transformer forward completed and returned a finite tensor in 0.696901 seconds.
- The first KV-cache `InferenceSession` step timed out after 120 seconds.
- The client-side queue adapter logged the first `ExpertRequest` being yielded into Hivemind's stream writer, then waited for the next request.
- The worker installed the `rpc_inference` trace wrapper but never logged `MFC_SERVER_RPC_INFERENCE=ENTER`.
- The worker supervisor detected client completion and shut the worker down cleanly.

Important correction: ordinary forward uses Hivemind's unary RPC path; `rpc_inference` is a bidirectional protobuf stream. A successful forward does not prove the streaming transport works.

## Diagnostic interpretation

The current trace does not prove that the protobuf request was successfully written to the libp2p stream. `MFC_CLIENT_STREAM_YIELD` occurs before Hivemind calls `P2P.send_protobuf`. The server's inference handler not being entered therefore leaves several possible failure points:

1. Client `call_binary_stream_handler` / stream-open setup.
2. Client protobuf write / flush.
3. Delivery of the libp2p stream to the worker's registered binary-stream handler.
4. Server-side protobuf parsing / dispatch to `TransformerConnectionHandler.rpc_inference`.

Do not label this as a Petals model-loading failure. Do not label it as a MatrixFlow TCP/TUN failure either.

## P2P stream instrumentation — confirmed failure boundary

The single-worker trace [#51896439044](https://github.com/pirateal/MatrixFlow/actions/runs/51896439044) established that:

- All 24 BLOOM-560M blocks loaded and the client discovered 24/24.
- Ordinary remote forward passed (about 0.22 seconds).
- The client successfully opened `TransformerConnectionHandler.rpc_inference` and wrote the first `ExpertRequest`.
- The client then received immediate EOF; the worker's Petals inference callback was never entered.

The raw-stream test [#51897465050](https://github.com/pirateal/MatrixFlow/actions/runs/51897465050) reproduced the same failure without Petals inference: the client opened `MatrixFlowStreamProbe.echo`, sent eight bytes, then received immediate EOF. The worker had registered both stream handlers and its P2P listener task was alive. The client stream's target peer ID matched the worker's exact P2P peer ID.

The local listener test in [#51897753943](https://github.com/pirateal/MatrixFlow/actions/runs/51897753943) then passed:
- The worker opened its own `ControlClient` Unix socket.
- It sent a synthetic `StreamInfo` for `MatrixFlowStreamProbe.echo` and an eight-byte payload.
- The callback entered, read all eight bytes, returned the 17-byte echo, and logged `MFC_SERVER_LOCAL_LISTENER_SELFTEST=PASS`.

**Conclusion:** the Python callback listener and handler registration are functional. The failure is in the remote p2pd/libp2p delivery path before the worker's local `ControlClient._handler` callback. This is not a Petals model, KV-cache, tokenizer, client queue, or local Unix socket problem.

### Next diagnostic

Commit [`03b46d0`](https://github.com/pirateal/MatrixFlow/commit/03b46d060c5c6a40ed391c39f8a6356e9d26df97) enables p2pd Go debug logging and filters the messages relevant to stream handler registration, inbound protocol dispatch, and `error dialing handler`. The next run is [#51898091965](https://github.com/pirateal/MatrixFlow/actions/runs/51898091965).

The p2pd debug trace in [run #51898091965](https://github.com/pirateal/MatrixFlow/actions/runs/51898091965) exposed the specific path mismatch:

- Go p2pd logged `error dialing handler`.
- The failing address was `unix tmp/hivemind-p2pclient-....sock` (relative path).
- The Python listener's actual socket was `/tmp/hivemind-p2pclient-....sock` (absolute path).
- The independent local Unix-socket self-test still passed, confirming the listener itself works.

A literal `/unix//tmp/...` cannot be parsed by the Python multiaddr string parser (`empty protocol path`). The corrected fix uses `/unix/%2Ftmp/hivemind-`: the `fspath` codec trims literal separators first, then percent-decodes `%2F`, placing the leading slash in the binary multiaddr. Both wrappers assert that serialized bytes contain `/tmp/hivemind-matrixflow-probe.sock` and that Python resolves the same absolute path before creating any P2P sockets. The next workflow run validates socket creation, inbound raw echo, then Petals streaming inference.

The key distinction in the next logs:
- `set stream handler` confirms p2pd registered the worker's local Unix endpoint.
- `error dialing handler` identifies a failed connection from p2pd to that local endpoint, including the precise error.
- An incoming-stream callback marker with an error after it would move the fault into framing/dispatch.
- No matching p2pd stream log despite the client opening a remote stream would indicate the remote protocol stream is not reaching this worker's p2pd host at all.

Keep testing with one worker. Do not retry seven-worker Hermes generation until raw echo and the first inference response both work.

## Concurrent Hermes 3 test

Run [#51894792767](https://github.com/pirateal/MatrixFlow/actions/runs/51894792767) passed its Hermes configuration/tokenizer/relay preflight. On the last inspection, its client and seven worker jobs were still running; their live job logs were not yet available from the GitHub connector. No token-generation success is recorded here.

## Runner scheduling

Several later TCP/TUN workflow attempts were queued because hosted runners had not started. A queued job has not begun execution; do not confuse runner scheduling delay with a test failure. Avoid creating overlapping duplicate runs while a prior network test is waiting for runners.
