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

## P2P stream instrumentation committed

Commit: [`1e77d01`](https://github.com/pirateal/MatrixFlow/commit/1e77d0145782fad67b201468c4346880c660515f)

Two dedicated entry points keep the previously tested Petals client/server scripts unchanged:

- `run_client_ipfs_stream_debug.py` traces libp2p stream open, the actual `ExpertRequest` protobuf write, and the first `ExpertResponse` read.
- `run_server_ipfs_stream_debug.py` confirms Hivemind's inference-handler registration and traces entry into the incoming P2P stream handler before Petals waits for its first request.

The single-worker workflow now invokes these wrappers and compiles them before model startup. Its first attempt, [#51896287976](https://github.com/pirateal/MatrixFlow/actions/runs/51896287976), failed before the model server launched because the added multi-line `py_compile` shell command had doubled continuation characters; the client was waiting for a worker that never started. This was a workflow syntax issue, not an inference or transport result. The continuation fix is in [commit `fea1c5a`](https://github.com/pirateal/MatrixFlow/commit/fea1c5ac88cac5bd78257c7a82f0727c04337e1b). Retest [#51896439044](https://github.com/pirateal/MatrixFlow/actions/runs/51896439044) is **in progress**. The worker completed dependency installation and passed supervisor validation (including its unit tests), then entered the Petals server step. The client runtime installation has now completed as well; both main execution steps are active. The live P2P stream markers are not yet retrievable while the jobs are running.

## Concurrent Hermes 3 test

Run [#51894792767](https://github.com/pirateal/MatrixFlow/actions/runs/51894792767) passed its Hermes configuration/tokenizer/relay preflight. On the last inspection, its client and seven worker jobs were still running; their live job logs were not yet available from the GitHub connector. No token-generation success is recorded here.

## Runner scheduling

Several later TCP/TUN workflow attempts were queued because hosted runners had not started. A queued job has not begun execution; do not confuse runner scheduling delay with a test failure. Avoid creating overlapping duplicate runs while a prior network test is waiting for runners.
