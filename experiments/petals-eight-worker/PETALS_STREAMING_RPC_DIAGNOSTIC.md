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

## P2P stream instrumentation — latest finding

The single-worker trace [#51896439044](https://github.com/pirateal/MatrixFlow/actions/runs/51896439044) establishes:

- All 24 BLOOM-560M blocks loaded on one worker.
- The client discovered 24/24 blocks.
- Ordinary remote forward passed in about 0.22 seconds.
- The client opened the `TransformerConnectionHandler.rpc_inference` stream.
- The first `ExpertRequest` protobuf write completed successfully.
- The client then received an immediate EOF (`IncompleteReadError: 0 bytes read on a total of 1 expected bytes`).
- The worker confirmed `rpc_inference` registration, but neither the protobuf stream handler nor its Petals method was entered.

This moves the problem below the model and below client-side queue handling: the request is written into a libp2p stream, but the worker-side Python callback does not receive it.

Retest [#51897465050](https://github.com/pirateal/MatrixFlow/actions/runs/51897465050) verified that the raw echo path fails in the same way as inference: the client opens `MatrixFlowStreamProbe.echo`, sends eight bytes, then receives immediate EOF. On the worker, the inference and echo handlers are registered, `listen_task_done=False`, but there is no `MFC_SERVER_CONTROL_STREAM=ENTER` and no raw echo callback. The worker peer ID in the client stream info exactly matches `MFC_PETALS_TRANSPORT_PEER_ID`, so peer selection is not the issue.

The next patch adds a local Unix-socket self-test that bypasses libp2p and sends a synthetic `StreamInfo` plus eight bytes directly to the worker's `ControlClient` listener. If it passes, the Python listener and callback are healthy and the failure lies in p2pd/libp2p's remote stream delivery. If it fails, the local callback listener setup is defective. This probe is in [commit `302ee2a`](https://github.com/pirateal/MatrixFlow/commit/302ee2a577355edb50dd4eb3e4ab5fa86726fd63).

Keep the next run at one worker. Do not restart the seven-worker Hermes layout until the single-worker raw echo and inference stream are working.

## Concurrent Hermes 3 test

Run [#51894792767](https://github.com/pirateal/MatrixFlow/actions/runs/51894792767) passed its Hermes configuration/tokenizer/relay preflight. On the last inspection, its client and seven worker jobs were still running; their live job logs were not yet available from the GitHub connector. No token-generation success is recorded here.

## Runner scheduling

Several later TCP/TUN workflow attempts were queued because hosted runners had not started. A queued job has not begun execution; do not confuse runner scheduling delay with a test failure. Avoid creating overlapping duplicate runs while a prior network test is waiting for runners.
