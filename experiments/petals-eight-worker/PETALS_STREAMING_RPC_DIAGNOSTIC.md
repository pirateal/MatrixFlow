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

## First successful Petals streaming inference

<badge>Verified PASS</badge> Run [#51898649797](https://github.com/pirateal/MatrixFlow/actions/runs/51898649797) completed successfully on both the client and worker jobs.

The fix is the percent-encoded absolute Unix multiaddress prefix:

`/unix/%2Ftmp/hivemind-`

It is applied on both client and server before P2P daemon/client sockets are created. A preflight assertion verifies both the encoded bytes and the Python-decoded value resolve to `/tmp/hivemind-...`.

### Evidence from the successful run

- `MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS`
- Worker local callback self-test passed.
- Remote raw echo passed: eight request bytes in, 17 response bytes out.
- Client discovered all 24 BLOOM-560M blocks on one CPU worker.
- Normal remote forward passed in 0.591 seconds.
- Server logged `MFC_SERVER_CONTROL_STREAM=ENTER`.
- Server logged `MFC_SERVER_P2P_STREAM_HANDLER=ENTER` and `MFC_SERVER_RPC_INFERENCE=ENTER`.
- Eight inference RPC responses returned, then the server inference stream exited cleanly.
- Client logged `KV_DECODE_STEP=1..8 RPC=PASS`.
- `TOKEN_GENERATION=PASS new_tokens=8`.
- Generated text: `The first step is to determine the number of`.
- Both GitHub Actions jobs completed successfully; worker supervisor shut Petals down after the client completed.

This confirms the earlier failure was the relative Unix socket path in the Hivemind/go-libp2p-daemon bridge, not the MatrixFlow relay or Petals KV-cache implementation.

### Longer-session validation

The client now defaults to 32 greedy decode steps per shared `InferenceSession` (configurable with `MF_GENERATION_TOKENS`). The worker allows a maximum inference/session length of 64, so this keeps the next test comfortably inside its configured bound. The 32-token run must pass every per-step RPC and print `TOKEN_GENERATION=PASS new_tokens=32` before we treat longer-session inference as stable.

## Concurrent Hermes 3 test

Run [#51894792767](https://github.com/pirateal/MatrixFlow/actions/runs/51894792767) passed its Hermes configuration/tokenizer/relay preflight. On the last inspection, its client and seven worker jobs were still running; their live job logs were not yet available from the GitHub connector. No token-generation success is recorded here.

## Runner scheduling

Several later TCP/TUN workflow attempts were queued because hosted runners had not started. A queued job has not begun execution; do not confuse runner scheduling delay with a test failure. Avoid creating overlapping duplicate runs while a prior network test is waiting for runners.


### 20-token repeat validation

Run [#51900392013](https://github.com/pirateal/MatrixFlow/actions/runs/51900392013) completed successfully on both the BLOOM client and worker jobs after the shared transport changes:

- The shared adapter asserted the absolute Unix socket path on the client and worker.
- Client discovered all 24/24 BLOOM blocks on one remote CPU worker.
- Ordinary remote forward passed in 0.4934 seconds.
- Raw remote echo passed.
- All 20 cached decode RPCs passed.
- `TOKEN_GENERATION=PASS new_tokens=20`.
- Generation elapsed 6.7852 seconds (about 2.95 tokens/second end-to-end for this small CPU test).
- Generated text: `The first step is to determine the number of points in the image that are in the image plane. The`.
- Both jobs completed successfully, and worker supervisor cleanup passed.

Related transport checks on the same commit also passed:
- [#51900392037](https://github.com/pirateal/MatrixFlow/actions/runs/51900392037): both independent workers passed the IPFS bootstrap plus Petals DHT bridge test.
- [#51900392046](https://github.com/pirateal/MatrixFlow/actions/runs/51900392046): Petals CLI install/import/command smoke test passed.

This validates the 20-token run. It does not yet resolve the 24th-request stream termination seen only in the 32-token experiment.

## Longer-session and Hermes follow-up

### BLOOM-560M 32-token probe

Run [#51898917942](https://github.com/pirateal/MatrixFlow/actions/runs/51898917942) confirmed the absolute Unix multiaddr correction remained active and the raw echo still passed. The first 23 cached decode RPCs returned successfully. The client then sent decode request 24, but received an immediate EOF before a response; the server-side inference stream exited at the same point. The client eventually raised an inference-session request timeout. The worker job itself completed its controlled shutdown successfully. The probe used prompt `The` (one token), requested 32 new tokens, and reserved a KV session of length 33 against the worker's configured 64-token inference limit, so the configured sequence-length ceiling does not explain this failure. Relay connection errors appeared later in the worker's teardown logs, after the stream had already closed; they are not proven to have caused the request-24 EOF.

This is **not** a 32-token pass. The exact failure boundary is after 23 successful responses, with the 24th request sent but not answered. The one-worker smoke test remains proven at eight tokens. The default longer-run smoke test has been set to 20 tokens while this 24th-request stream boundary is investigated; `MF_GENERATION_TOKENS` remains configurable for further tests.

### Hermes 3 route-discovery correction

The seven-worker Hermes run [#51894792767](https://github.com/pirateal/MatrixFlow/actions/runs/51894792767) loaded all seven four-block shards successfully (28/28 model blocks) and completed DHT bootstrap. The client then hung at `ROUTE_REFRESH=START` without printing a route status.

Inspection of Petals 2.3's `RemoteSequenceManager` showed that `update(wait=True)` waits for its background `_thread`, but constructing a manager does not start that thread. The BLOOM client already carried the required explicit `manager._thread.start()`; the Hermes client did not. The Hermes client now starts and verifies that thread before its first route refresh, then asserts that the effective client DHT prefix and every block UID use the workflow's run-specific prefix.

The absolute Unix socket correction is also now installed in the shared `ipfs_hivemind_patch.py` adapter. It is version-adaptive: multiaddr 0.3.x uses `/unix/%2Ftmp/...`, while the older 0.0.9 codec falls back to `/unix//tmp/...` (which decodes to a `//tmp/...` absolute filesystem path on Linux). The helper probes the actual serialized path before allowing P2P startup. All workflows importing `MatrixFlowIPFSDHT` receive the fix before creating a Hivemind P2P daemon.

The next Hermes run must show:
- `MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS` on both client and workers.
- `CLIENT_EFFECTIVE_DHT_PREFIX=matrixflow-hermes3-<run_id>`.
- `ROUTE_MANAGER_THREAD_STARTED=PASS`.
- `REMOTE_BLOCK_COVERAGE=28/28` and seven distinct workers.
- A successful remote inference/tool-call format validation before the Hermes experiment is counted as complete.

