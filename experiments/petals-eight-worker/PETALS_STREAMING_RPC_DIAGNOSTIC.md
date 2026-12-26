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

Run [#51898917942](https://github.com/pirateal/MatrixFlow/actions/runs/51898917942) confirmed the absolute Unix multiaddr correction remained active and the raw echo still passed. The first 23 cached decode RPCs returned successfully. The client then sent decode request 24, but received an immediate EOF before a response; the server-side inference stream exited at the same point. The client eventually raised an inference-session request timeout. The worker job itself completed its controlled shutdown successfully.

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

## Verified 20-token cached-inference control and Hermes prefill limit correction

### Stable one-worker control — PASS

Run [#51903261124](https://github.com/pirateal/MatrixFlow/actions/runs/51903261124) completed successfully on both client and worker jobs using the stable Petals/Hivemind CPU runtime:

- Worker announced and served all 24/24 BLOOM-560M blocks on one CPU runner.
- Direct remote forward passed.
- Client reused one explicit `InferenceSession` and completed 20 sequential cached decode RPCs.
- Client logged `MFC_CLIENT_P2P_STREAM_SEND=PASS` and `MFC_CLIENT_P2P_STREAM_RECEIVE=PASS tensors=1` for each request.
- Worker-side tracing showed 20 `MFC_SERVER_RPC_INFERENCE=RESPONSE` events and 20 `MFC_SERVER_P2P_STREAM_HANDLER=RESPONSE` events.
- Client ended the stream cleanly and logged `TOKEN_GENERATION=PASS new_tokens=20`.
- Generated text: `The first step is to determine the number of points in the image that are in the image plane. The`.

This proves the MatrixFlow P2P stream and Petals KV-cache decode path for this one-worker BLOOM configuration. It does not, by itself, prove Hermes 3 or a multi-worker Llama run.

### Hermes 3 worker prefill configuration defect — corrected, awaiting run

Inspection of the pinned Petals source at commit `22afba627a7eb4fcfe9418c49472c6a51334b8ac` identified a concrete mismatch in the Hermes workflow:

- Petals `PrioritizedTaskPool` defines `max_batch_size` in **total tokens**, calculated as batch size multiplied by sequence length.
- Its task submission path explicitly raises `ValueError` when a task's token count exceeds `max_batch_size`.
- The Hermes worker command had `--max_batch_size 1`, while the client sends a multi-token tool prompt as its first prefill request. That setting cannot accept a prompt longer than one token.
- The worker's `--inference_max_length` was already 256, so the limit was inconsistent with the context it was configured to serve.

Corrected the Hermes worker command to `--max_batch_size 256`, matching `--inference_max_length 256`. This still limits requests to one sequence (batch size 1), but allows a prefill up to the worker's configured sequence length. The change is in commit [127777d](https://github.com/pirateal/MatrixFlow/commit/127777d50a23170522d96c777e657895cbbd9cf1).

This is a source-confirmed configuration defect and a necessary fix. The workflow now shares `MF_WORKER_MAX_LENGTH=256` and `MF_WORKER_MAX_BATCH_TOKENS=256` between the server command and client generation budget. Its preflight imports the exact `make_tool_prompt()` function used by the client, tokenizes that prompt, and verifies that the real prefill fits both configured caps before the model workers start.

The corrected run [#51903991638](https://github.com/pirateal/MatrixFlow/actions/runs/51903991638) has completed its preflight successfully. The exact prompt produced by the client's `make_tool_prompt()` helper measured **205 tokens**; the worker max length and max batch-token limits were both 256, and the run logged `HERMES_WORKER_PREFILL_CAPACITY=PASS`. This confirms that the earlier one-token cap was incompatible with the real prompt. The seven model-worker jobs are still queued, so inference is not yet verified. Earlier queued run [#51903722306](https://github.com/pirateal/MatrixFlow/actions/runs/51903722306) contains the 256-token worker-cap fix but predates the shared-capacity preflight and workflow-serialization refinements. Do not count Hermes as passing until a corrected run demonstrates 28/28 remote blocks, successful prefill and cached decode RPCs, a parsed `get_cluster_status` call for cluster `alpha`, and successful client/worker job conclusions.

### Hermes diagnostic improvements

- Commit [c447c95](https://github.com/pirateal/MatrixFlow/commit/c447c95dda68a70b3f11e8f8d2e394389a7f1b90) changed the server-side inference trace to log `BaseException` terminations, including `asyncio.CancelledError`, not only ordinary exceptions.
- Commit [7db0840](https://github.com/pirateal/MatrixFlow/commit/7db0840cd839c24a61a13fc00ad75502527185cb) changed Hermes generation to use one explicit Petals `InferenceSession`, one token per decode RPC, and bounded request retries/timeouts. It also traces requests entering the client's queue-to-stream adapter.
- Earlier Hermes run [#51900591406](https://github.com/pirateal/MatrixFlow/actions/runs/51900591406) discovered all 28 blocks across seven workers, but did not complete inference. That remains a failed inference attempt, not a success.


### Petals runner concurrency control

The Hermes workflow previously used `matrixflow-petals-hermes3-${{ github.run_id }}` as its concurrency group. Because every run has a unique ID, that did not serialize anything and allowed multiple seven-worker model swarms to compete for hosted runners. Commit [4720689](https://github.com/pirateal/MatrixFlow/commit/472068905e9547378d5561c191ea431d483f0761) aligns it with the shared per-branch `matrixflow-petals-${{ github.ref }}` group used by the other Petals workflows, cancelling superseded runs instead of allowing duplicate model loads.

### Follow-up: route wait window and worker shell invocation correction

Two more workflow defects were found while checking why the seven-worker client timed out before all shards appeared:

1. The client route wait was 600 seconds, while some worker jobs were still in their install/load steps. In separate runs the absent shard varied (blocks 16–19 in one run, 24–27 in another) and the corresponding worker job was still active or waiting for a hosted runner. This is a startup/availability timing symptom, not a fixed bad block range. Commit [217e24b](https://github.com/pirateal/MatrixFlow/commit/217e24b878e6ff55af12105304fc44ea53b7c203) extends route discovery to 1,020 seconds, while the server's own load command remains capped at 1,080 seconds. The client step/job bounds are now 21/23 minutes, preserving a hard timeout rather than polling forever. Default generation is bounded to 48 tokens after routes become available.

2. The explanatory comments for `--max_batch_size` had been placed directly after a shell line ending in `\\`. Bash consumes the escaped newline before parsing comments; that interrupted the multi-line command and meant the worker-side CLI argument was not reliably part of the Python command. Commit [c86ed3a](https://github.com/pirateal/MatrixFlow/commit/c86ed3acf71dd3c72f29b3ef18b17fdd6a469148) moves the comments before the command and keeps `--max_batch_size "$MF_WORKER_MAX_BATCH_TOKENS"` inside the continued Petals invocation.

The newest run [#51904961306](https://github.com/pirateal/MatrixFlow/actions/runs/51904961306) is queued on commit `c86ed3a` at the time of this note. It is the first run containing the worker-side shell correction and the longer bounded route wait. The 205-token preflight from #51903991638 validated the exact prompt but that run was cancelled before worker-side inference; it must not be counted as a distributed model pass.

## Larger-model scale-up: Hermes 3 Llama 3.1 8B across eight CPU runners

### Model choice

The initial 7B candidate `NousResearch/Nous-Hermes-llama-2-7b` was not a good fit for the current ephemeral-runner loader. Petals' pinned server loader checks for a safetensors index; if none exists it downloads the complete non-sharded weight file. This checkpoint exposes a single 13.5 GB `model.safetensors` file, larger than the worker's configured 8 GB model cache. The attempted 7B run also exposed a separate workflow-generation defect: literal backslashes were written before GitHub matrix expressions, so Petals received ranges such as `\\12:16` and rejected them before any model block was loaded. That 7B workflow and its client script were removed rather than retained as a misleading test target. The attempted run [#51905992013](https://github.com/pirateal/MatrixFlow/actions/runs/51905992013) did pass preflight for the 32-layer Llama config, but all eight worker jobs failed at argument parsing with values such as `\\12:16` and `\\24:28`; no 7B model blocks were loaded. The client job was left waiting and is not counted as an inference result.

The replacement is [NousResearch/Hermes-3-Llama-3.1-8B](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B). It keeps the standard Llama architecture Petals already imports, has 32 transformer layers and hidden size 4096, provides a native Hermes ChatML tool-call template, and its repository includes `model.safetensors.index.json` with four indexed safetensors shards rather than one monolithic weight file. Petals' indexed server loader selects only files containing the assigned layer prefix, which is why this layout is preferable for ephemeral CPU workers. The model uses Meta's Llama 3.1 license, not an MIT license.

### Eight-runner layout

The new workflow `matrixflow-petals-hermes3-8b-eight-worker.yml` assigns four consecutive transformer layers to each distinct GitHub-hosted Linux runner:

| Worker | Layer range |
|---|---:|
| hermes3-8b-worker-0 | 0–3 |
| hermes3-8b-worker-1 | 4–7 |
| hermes3-8b-worker-2 | 8–11 |
| hermes3-8b-worker-3 | 12–15 |
| hermes3-8b-worker-4 | 16–19 |
| hermes3-8b-worker-5 | 20–23 |
| hermes3-8b-worker-6 | 24–27 |
| hermes3-8b-worker-7 | 28–31 |

Petals' pinned `free_disk_space_for()` implementation was inspected in `src/petals/utils/disk_cache.py`: before fetching a shard it accounts for the configured cache ceiling and removes the least-recently-used cached files until the incoming file fits. This is the mechanism intended to let workers 2, 5 and 7 fetch their two mapped shard files sequentially under an 8 GB cache ceiling; their already-loaded layer tensors remain resident in process memory.

The workflow preflight installs the same Petals source revision used by the validated Hermes 3 setup (`22afba627a7eb4fcfe9418c49472c6a51334b8ac`), validates `model_type=llama`, `LlamaForCausalLM`, 32 layers, hidden size 4096, the tokenizer's native chat template, and the exact indexed checkpoint. It walks the weight map and prints the distinct shard files required for each four-layer worker range before eight model runners are scheduled.

Workers use `--max_batch_size 256` and `--inference_max_length 256`, fixing the earlier one-token prefill limit. The client reuses the existing explicit Petals `InferenceSession`, performs one-token cached decode RPCs, records the actual owner of every remote layer, and validates the returned `get_cluster_status(cluster=alpha)` tool-call JSON. Tool calls are parsed only; they are not executed.

### Acceptance criteria

Do not count the experiment as passed until the same run proves all of the following:

- Preflight logs `SAFETENSORS_INDEX=PASS`, four unique shard files, all 32 layer prefixes, and `HERMES3_8B_PREFLIGHT=PASS`.
- Eight distinct worker names announce their exact assigned ranges, with every one of the 32 remote blocks online.
- Client logs `REMOTE_BLOCK_COVERAGE=32/32` and `REMOTE_WORKER_COUNT=8`, followed by `DIRECT_RPC_TEST=PASS`.
- The client logs successful cached decode RPCs and a generated token response.
- The parser emits `HERMES_TOOL_CALL_FORMAT=PASS` with the expected tool name and `cluster=alpha`.
- All eight worker jobs and the distributed client job finish successfully.

The first run is [#51906554786](https://github.com/pirateal/MatrixFlow/actions/runs/51906554786), created from commit [0a58833](https://github.com/pirateal/MatrixFlow/commit/0a588332e6b2c487304b76ef12c533ea762a959e). Its preflight has now passed with Petals `2.3.0.dev2` and Transformers `4.43.1`:
- `MODEL_TYPE=llama`, `MODEL_ARCHITECTURE=['LlamaForCausalLM']`, `MODEL_BLOCKS=32`, `MODEL_HIDDEN_SIZE=4096`.
- Tokenizer reports a native chat template; the exact client tool prompt is 206 tokens, and the 48-token generation budget fits the configured 256-token worker context.
- The safetensors index contains four shards and all 32 block prefixes.
- Preflight printed the per-worker file map. Workers 0/1 use shard 1; workers 3/4 use shard 2; worker 6 uses shard 3; worker 2 spans shards 1+2; worker 5 spans shards 2+3; worker 7 spans shards 3+4.

The eight model-worker jobs and the client job have started runtime installation. This is preflight/model-layout validation only: no remote block announcement, 32/32 coverage, generated token response or tool-call parse has passed yet.


## Post-run investigation: Hermes 3 Llama 3.1 8B eight-worker run #51906554786

Run [#51906554786](https://github.com/pirateal/MatrixFlow/actions/runs/51906554786) completed with failure. Its preflight passed, but it did **not** run inference: the client never reached the forward pass or token generation.

The client route log repeatedly showed:

```text
ROUTE_STATUS blocks=32/32 missing=[0, 1, 2, 3, 8, 9, 10, 11] peer_count=6
```

The `blocks=32/32` field in that build was misleading: it reported the 32 configured block slots, not the count of online blocks. The correct online count was 24/32. After its bounded 1,150-second route wait, the client exited with:

```text
Expected 32 online blocks from 8 workers;
found blocks=32, missing=[0, 1, 2, 3, 8, 9, 10, 11], peers=6
```

### Root cause A — stale multiaddr compatibility registry in that run

Workers 0 and 2 failed during DHT relay setup before they could announce their assigned blocks. Both logs contained:

```text
MFC_IPFS_DHTNODE_SETUP_ERROR=BinaryParseError:
Invalid binary MultiAddr protocol 280: Unknown Protocol
```

Protocol 280 is `webrtc-direct`; 281 is `webrtc`. The py-multiaddr registry pinned by the Petals/Hivemind stack did not know these protocol codes. The earlier MatrixFlow compatibility shim registered WebTransport (465) and certhash (466), but not 280/281.

The adapter now registers and round-trip tests all four codes (280, 281, 465, 466). This is present on the current branch in `ipfs_hivemind_patch.py`. The independent two-runner DHT bridge regression [#51909239635](https://github.com/pirateal/MatrixFlow/actions/runs/51909239635) passed: the peers established relay circuits, exchanged a 65,536-byte payload with SHA-256 verification, and returned an acknowledgement. That validates the compatibility/transport path, but does not itself prove the 8B model inference path.

### Root cause B — worker timeout does not terminate child processes

Workers 1, 3, 4, 5, 6 and 7 each announced and loaded their assigned four transformer blocks. Their jobs nevertheless ended as failures at the GitHub Actions step timeout. The workflow command used:

```bash
timeout --foreground --signal=TERM --kill-after=12s 1260s ...
```

GNU `timeout --foreground` does not time out child processes. Petals starts child processes for the Hivemind DHT / P2P machinery; those children kept the output pipe alive after the top-level server was signalled. The shell never reached its `SERVER_EXIT` and block-confirmation checks before GitHub's outer step timeout, and runner cleanup reported orphan Python / `p2pd` processes.

The workflow still needs this correction:

```bash
timeout --signal=TERM --kill-after=12s 1260s ...
```

Removing `--foreground` lets timeout manage the command process group so the child processes are terminated too, the pipe closes, and the shell can validate the worker log. This process-supervision correction is separate from the already-applied multiaddr registry correction.

### Run accounting

- Preflight: PASS.
- 24/32 transformer blocks were loaded by the six workers that completed DHT setup.
- Workers 0 and 2: FAILED before block announcement due to unknown multiaddr protocol 280 in the old run commit.
- Worker job completion: FAILED; the six successful block loaders were then cut off by the outer step timeout / orphan-process cleanup.
- Client route discovery: FAILED after the bounded wait.
- Forward RPC, cached decode, generated token response, and tool-call parsing: NOT RUN.

A newer 8B run [#51909239696](https://github.com/pirateal/MatrixFlow/actions/runs/51909239696) was launched from a commit that includes the 280/281 registry fix. Its preflight passed and its model-worker/client steps started. Its result must be inspected separately; do not infer 8B inference success from the earlier bridge regression or from the preflight.


## Hermes 3 8B: unary forward passes, first KV stream resets — 26 December 2026

Run [#51910076712](https://github.com/pirateal/MatrixFlow/actions/runs/51910076712) passed model preflight and established 32/32 online transformer blocks across eight distinct CPU workers.

The client completed an ordinary one-token remote Llama forward:

- `DIRECT_RPC_TEST=PASS`
- logits shape: `(1, 1, 128256)`
- elapsed: 4.266900 seconds

It then opened all eight Petals `rpc_inference` streams successfully. On the first cached prefill request, the client logged `MFC_CLIENT_P2P_STREAM_SEND=START` but never logged `SEND=PASS`; the response reader received `ConnectionResetError: [Errno 104] Connection reset by peer`. All eight worker-side handlers were entered and then cancelled before emitting an inference response. No token was produced.

This shows that the eight-worker model route and unary remote compute are functioning. It isolates the outstanding defect to the first bidirectional KV-cache request/response exchange.

The first tool prompt is 206 tokens. The known-good one-worker BLOOM-560M stream tests used the one-token prompt `The`. A larger activation payload is therefore a plausible cause, but it is not yet established.

### Next size-scaled isolation

The next diagnostic uses separate probe scripts, without changing the shared 3B Hermes client:

- The worker registers a framed raw echo stream with request sizes 64 KiB, 256 KiB, 1 MiB and 4 MiB. It returns the exact payload; the client verifies length and SHA-256.
- The client retains the direct 8B unary-forward test, then truncates the KV prompt to one token for diagnostic mode and requests two cached decode tokens.
- The client logs serialized `ExpertRequest` byte size and captures `BaseException` from the protobuf send task, including cancellation.
- The worker uses the existing debug wrapper, including low-level p2pd/control-stream tracing and a local UNIX callback self-test.
- The run will distinguish a raw libp2p size/backpressure limit from a Petals protobuf/RPC-specific failure. A diagnostic-mode token is not counted as a valid Hermes tool call.

The new diagnostic must show raw echo byte/hash results, a successful 1-token prefill/decode if the small-request path works, or the exact first transport boundary if it does not. No 8B generated-token success has been recorded as of this report entry.


### Follow-up: debug-wrapper socket override corrected

The first size-scaled diagnostic attempt, [#51910982273](https://github.com/pirateal/MatrixFlow/actions/runs/51910982273), did not reach model serving. All eight workers failed before loading their assigned layers because the copied debug wrapper unconditionally reset `P2P._UNIX_SOCKET_PREFIX` to `/unix/%2Ftmp/...`.

On this pinned runner environment, the compatibility adapter had correctly selected `/unix//tmp/...`, which decodes to the absolute Linux socket path `//tmp/hivemind-...`. The wrapper then overwrote that valid choice and its own strict check failed:

```
MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS path=//tmp/hivemind-matrixflow-probe.sock
RuntimeError: Hivemind UNIX multiaddr did not serialize an absolute /tmp path
```

This was a diagnostic-wrapper defect, not an inference or networking result. The wrapper now preserves the version-adaptive selection made by `ipfs_hivemind_patch.py` and checks that the decoded path is absolute and resolves under `/tmp`. The workflow preflight imports the debug wrapper and verifies this path before starting the eight workers.


## Verified cached decoding and measured stream-size failure — 26 December 2026

The corrected worker wrapper and UNIX socket assertion completed successfully in run [#51911768682](https://github.com/pirateal/MatrixFlow/actions/runs/51911768682).

Run artifact **petals-hermes3-8b-eight-worker-inference** reports:

- Complete route: 32/32 remote transformer blocks across eight workers.
- Ordinary unary remote forward: `DIRECT_RPC_TEST=PASS`, logits shape `(1, 1, 128256)`, approximately 4.267 seconds.
- Raw stream echo on worker 0: 65,536 bytes round-tripped with exact SHA-256 in 2.24 seconds.
- Raw echo at 262,144, 1,048,576 and 4,194,304 bytes each failed with `ConnectionResetError`.
- Full Hermes tool prompt size: **206 tokens**. In this run it was deliberately truncated to one token for isolation.
- Cached inference session: two decode RPCs returned tokens; the diagnostic generation took approximately 9.98 seconds and emitted `Question:`.
- The generated string did not contain a valid `get_cluster_status` tool call; no tool was executed.

This is the first confirmed generated output from the distributed 8B model, but it proves only the one-token diagnostic prompt path. The raw echo size ladder also establishes a size-dependent bidirectional stream failure; the exact boundary and root cause remain open.

### Flow-controlled stream and full-prompt micro-prefill experiment

The next run changes both ends of the P2P byte path to use 16 KiB writes with an `await writer.drain()` after each chunk. Hivemind's pinned default writes 64 KiB fragments but drains only after enqueueing the complete serialized message; the raw echo test had written its entire request in one operation.

The client will then process the **original 206-token prompt** in ordered 3-token micro-prefill calls inside one Petals `InferenceSession`. Each call retains the same remote KV cache, so the prompt is not truncated or reordered. Greedy decode then requests two output tokens.

Acceptance is explicit: all 206 prompt tokens must be processed (`KV_PREFILL_CHUNK=...` through the final chunk), decode RPCs must return real token IDs, and every successful raw echo must match its original length and SHA-256. This remains a diagnostic (not a full tool-call pass); if 3-token prefill is still too large, the next test will reduce the chunk width.
