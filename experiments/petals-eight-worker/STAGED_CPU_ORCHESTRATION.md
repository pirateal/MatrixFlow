# Staged CPU orchestration for Petals

Date: 2026-12-26  
Branch: `cache-aware-matrixflow-lab`

## Purpose

Replace the simultaneous four-worker launch with one control runner that starts model workers sequentially. The coordinator advances to the next worker only after the current worker has installed the pinned runtime, loaded its assigned model blocks, and announced the assigned block range to Petals.

This is intended to reduce simultaneous package downloads, model-shard downloads, CPU spikes, DHT registration races, and confusing startup logs. It does not make the model's sequential token path faster by itself.

## Workflow topology

- [Staged coordinator](../../.github/workflows/matrixflow-petals-hermes3-staged-controller.yml): one GitHub-hosted runner acts as control plane and inference client.
- [Staged worker](../../.github/workflows/matrixflow-petals-hermes3-staged-worker.yml): one separately dispatched GitHub Actions run hosts one assigned eight-layer range.
- The worker workflow also exists on the repository default branch so GitHub's `workflow_dispatch` endpoint can start it against the selected feature branch. The default-branch copy is dispatch-only; model experiments run against the chosen ref.
- The coordinator creates one run-specific issue mailbox and records each child workflow run ID there.
- The coordinator dispatches worker 0, waits for its explicit Petals block-range announcement, then dispatches worker 1, worker 2, and worker 3 in order.
- Each ready worker stays alive in its own workflow run while later workers start.
- Only after all four ready markers are present does the coordinator start the inference client.
- The coordinator cleanup job cancels every child worker run recorded in the mailbox and closes the mailbox, including when the coordinator fails.

## Worker layout

| Worker | Transformer blocks |
|---:|---|
| 0 | 0–7 |
| 1 | 8–15 |
| 2 | 16–23 |
| 3 | 24–31 |

The end of each block range is exclusive in the Petals CLI. The coordinator preflight checks the model architecture, tokenizer/chat template, sharded safetensors index, and each block's shard mapping before it launches workers.

## Stage gates and failure handling

A worker is not marked ready just because its process exists or one weight tensor loaded. It must emit Petals' explicit `Announced that blocks range` log message. If the worker exits before announcing, or fails to announce before the per-stage deadline, the coordinator stops the sequence and cleanup cancels already-started workers.

The controller checks the child workflow state while waiting for the worker's readiness marker. It starts no later worker after a failed or timed-out stage.

The staged first inference run is deliberately conservative: eight output tokens, 16-token prefill chunks, one CPU thread per BLAS/OpenMP pool, and bounded route/request timeouts. Increase output length only after block discovery and the first distributed RPC are stable. Workers publish a failure marker on failed jobs so the coordinator can distinguish a startup failure from a slow startup.

## What this architecture does and does not prove

It proves worker startup order and model-block readiness only when the corresponding run logs show each stage gate passing. It does not prove successful distributed inference. The client must still report:

- `REMOTE_BLOCK_COVERAGE=32/32`
- `REMOTE_WORKER_COUNT=4`
- `DIRECT_RPC_TEST=PASS`
- successful cached prefill/decode and generated output
- measured prefill time, decode time, and decode tokens/second.

The four-runner mailbox smoke test [#51917072740](https://github.com/pirateal/MatrixFlow/actions/runs/51917072740) independently proved that four GitHub-hosted jobs can publish identity records for one coordinator to collect. That test used GitHub HTTPS/API messages; it was not a direct TCP or libp2p worker mesh.

## Why use workflow dispatch

The coordinator uses the repository-scoped `GITHUB_TOKEN` with `actions: write` to dispatch one worker workflow at a time. GitHub documents `workflow_dispatch` as an exception to the normal rule that events made with `GITHUB_TOKEN` do not trigger another workflow. The worker workflow must be present on the default branch for dispatch, and the request selects `cache-aware-matrixflow-lab` as the execution ref.

## Current run

The first staged coordinator run is [#51917834838](https://github.com/pirateal/MatrixFlow/actions/runs/51917834838). Its preflight and worker stages must be read from that run before marking the staged deployment successful. Do not copy success claims from the earlier parallel-matrix experiment to this staged design.


## Orchestration debugging history

- [Coordinator run #51917834838](https://github.com/pirateal/MatrixFlow/actions/runs/51917834838) passed coordinator mailbox creation and model preflight. GitHub successfully created worker run [#51917978041](https://github.com/pirateal/MatrixFlow/actions/runs/51917978041), but the dispatch endpoint returned an empty response body. The first controller incorrectly treated the missing body as a failed dispatch and did not retain the child run ID.
- The orphaned worker run #51917978041 was explicitly cancelled by [cleanup run #51918086730](https://github.com/pirateal/MatrixFlow/actions/runs/51918086730).
- [Coordinator run #51918168720](https://github.com/pirateal/MatrixFlow/actions/runs/51918168720) added run-ID discovery by a unique worker `run-name`, but the Actions API installation rate limit was exhausted before dispatch/lookup completed.
- [Coordinator v2 run #51918214249](https://github.com/pirateal/MatrixFlow/actions/runs/51918214249) is the next attempt with the run-name lookup and worker readiness gates. Do not mark it successful until its worker runs and cleanup finish.
- [Cancellation helper](../../.github/workflows/matrixflow-cancel-workflow-run.yml) is now a manual `workflow_dispatch` utility that accepts a run ID.


## Coordinator v3: worker self-registration (current implementation)

Coordinator v2 exposed a second failure mode after the v1 run-list lookup: the installation API rate limit was reached during the Actions workflow-run lookup. V3 removes that dependency.

1. The coordinator dispatches one worker run and does not query the Actions run-list endpoint.
2. As its first step, the worker checks that the parent coordinator job is still active.
3. The worker posts a `MFSTAGED_STARTED_<controller>_worker_<n>` mailbox marker containing its own `GITHUB_RUN_ID`.
4. Only then does that worker install Petals, load its assigned range, and launch the server.
5. It posts either `MFSTAGED_READY_<controller>_worker_<n>` after the explicit Petals block-range announcement, or a `MFSTAGED_FAILED_...` marker if startup fails.
6. The coordinator reads the mailbox at 30-second intervals and dispatches the next worker only after READY.
7. Cleanup extracts child run IDs from STARTED markers and cancels those workflow runs without first querying each run's status.

This uses one worker-side Actions API status read to verify its parent, plus issue-mailbox messages for orchestration. It avoids the repeated coordinator Actions run-list and per-child status requests that exhausted the installation rate limit in v1/v2.

Current workflow run: [#51918759944](https://github.com/pirateal/MatrixFlow/actions/runs/51918759944). At the time of this update the coordinator mailbox had been created and the coordinator was installing its client runtime; model preflight, staged worker dispatch, block announcements, and inference had not yet been verified.


## Coordinator v4: reduce authenticated API traffic

V3 passed client preflight, but its first child worker failed at the authenticated Actions-job lookup with HTTP 403 (installation API rate limit). V4 changes the control plane again:

- Workers check the public coordinator issue state with an unauthenticated HTTPS GET before installing Petals, again after installation, and periodically while waiting for the server's block announcement.
- A closed mailbox causes a late or still-starting worker to skip installation/server launch or terminate its startup process.
- Workers publish a single READY marker containing their own child workflow run ID after the exact Petals block-range announcement, or a FAILED marker if startup fails. No separate STARTED marker is needed.
- The coordinator reads public issue comments using unauthenticated HTTPS GET every 90 seconds; authenticated requests are kept for the four workflow dispatches, worker result comments, cancellation requests, and mailbox closure.
- Cleanup extracts child run IDs from READY/FAILED markers and cancels those runs.

Current run: [#51919240630](https://github.com/pirateal/MatrixFlow/actions/runs/51919240630). The mailbox was created; the coordinator is currently installing its pinned Petals CPU client runtime. Its model preflight and staged worker startup still need to pass before inference can be claimed.


## Verified first Hermes model shard on one staged runner

The v4 experiment provides the first confirmed staged model-load result:

- Coordinator: [run #51919240630](https://github.com/pirateal/MatrixFlow/actions/runs/51919240630)
- Worker 0: [run #51919392657](https://github.com/pirateal/MatrixFlow/actions/runs/51919392657)
- Runner: AMD EPYC 9V45 96-Core Processor
- Assigned Petals range: `0:8`
- Exact worker log: `Announced that blocks range(0, 8) are joining`
- Exact load evidence: Hermes blocks 0, 1, 2, 3, 4, 5, 6, and 7 each logged as loaded.
- Worker READY marker carried its child run ID and the `0:8` range.

The worker was deliberately cancelled after the coordinator failed, so it did not serve a distributed inference request. This verifies one eight-layer model shard can load on one runner; it does not verify all 32 layers or token generation.

The v4 coordinator failed because the public issue-comments REST read returned HTTP 403. Its authenticated cleanup read failed too. The worker itself had completed installation, model preflight, shard validation, server startup, range announcement, and all eight layer loads. The worker was stopped using the explicit cleanup workflow.

## Coordinator v5: Git refs as the control plane

V5 replaces issue/API mailbox reads with Git transport:

- The coordinator creates an active lease branch named `mf-hermes-v5-<run>-active`.
- It dispatches worker 0 and waits for a per-worker status ref using `git ls-remote`; it fetches the tiny JSON status file with `git fetch`.
- The worker checks for the active lease before setup, after runtime installation, and periodically while serving.
- A worker publishes READY or FAILED JSON on its own status branch. The JSON records controller ID, child run ID, worker index, block range, host, CPU, boot ID, and readiness time.
- The coordinator advances only after it validates that worker's status and block range.
- Cleanup deletes the active lease and all worker status refs. Workers stop when the lease disappears.

This avoids issue comments and repeated Actions REST reads. Four workflow-dispatch POSTs are still required to launch the four workers.

### Stricter readiness gate

The first worker's log showed that Petals announces its block range before all the assigned weights are loaded. Therefore, the v2 worker workflow now waits for both:
1. the explicit `Announced that blocks range` log line; and
2. a `Loaded <model> block N` line for every block in its assigned exclusive range.

For example, worker 0 is not READY until blocks 0 through 7 have each logged as loaded. This prevents the coordinator from launching worker 1 while worker 0 is still downloading/deserializing its shard.

Current v5 coordinator: [run #51920099154](https://github.com/pirateal/MatrixFlow/actions/runs/51920099154). At the time of this update it had completed checkout and Python setup and was installing the pinned client runtime. No v5 worker run or Git readiness ref had yet been reported.


## v5 live run and v6 safety fallback

The latest v5 trial is [coordinator run #51920397358](https://github.com/pirateal/MatrixFlow/actions/runs/51920397358):

- CPU client runtime installation: passed.
- Model/tokenizer/shard-map/MatrixFlow adapter preflight: passed.
- Coordinator lease branch creation: passed.
- Worker 0 dispatch: passed; child run [#51920514655](https://github.com/pirateal/MatrixFlow/actions/runs/51920514655).
- Worker 0 completed its own lease checks, pinned CPU runtime installation, and shard-assignment validation.
- Worker 0's Petals server step is still in progress. At the last check, only the active lease ref existed; no worker READY ref had yet been observed. The controller has not dispatched worker 1.

An earlier v5 attempt [#51920248420](https://github.com/pirateal/MatrixFlow/actions/runs/51920248420) passed preflight but its coordinator-lease push was rejected because the proposed branch included a GitHub workflow-file change without the required workflow permission. The later v5 attempt did create the active lease, but its worker status ref still needs to be confirmed.

The v6 fallback is [queued as run #51920606265](https://github.com/pirateal/MatrixFlow/actions/runs/51920606265). It keeps the same staged Petals plan and relay configuration, but creates lease/status commits as children of main using a temporary Git index. That way each pushed ref adds only the .matrixflow/staged marker file and does not carry feature-branch workflow diffs. V6 uses the worker v2 workflow with main-based status commits and the strict per-layer load gate.

Do not claim v5 or v6 distributed generation until a run shows all four validated status refs, REMOTE_BLOCK_COVERAGE=32/32, a successful distributed RPC, and cached decode metrics.

## Follow-up live status: v5 worker 0 still in startup

Checked again on 2026-12-26 after the v5 worker had been running:

- Coordinator [#51920397358](https://github.com/pirateal/MatrixFlow/actions/runs/51920397358) remains `in_progress`.
- Worker 0 [#51920514655](https://github.com/pirateal/MatrixFlow/actions/runs/51920514655) remains `in_progress`.
- The coordinator's pinned client install, full model preflight, and Git lease creation are still confirmed successful.
- Worker 0's lease checks, pinned Petals CPU install, and assigned-range validation are confirmed successful.
- The worker is still in `Serve assigned blocks, publish Git-ref readiness, and watch coordinator lease`. The active lease branch exists, but `mf-hermes-v5-51920397358-worker-0-ready` does not yet exist.
- The coordinator is still waiting at the first stage gate. Workers 1, 2, and 3 have not been dispatched.
- No distributed RPC, generated token, or token-speed measurement has been demonstrated by this v5 run.

The worker readiness loop checks for Petals' block-range announcement plus an explicit `Loaded NousResearch/Hermes-3-Llama-3.1-8B block N` line for every block 0–7. Its local readiness loop is bounded to 240 five-second checks (20 minutes). The coordinator stage deadline is 1,500 seconds (25 minutes). This is intentionally stricter than the earlier v4 gate, which proved all eight layer loads on a separate runner but did not maintain a live server for a completed distributed request.

V6 [#51920606265](https://github.com/pirateal/MatrixFlow/actions/runs/51920606265) remains queued behind the v5 concurrency group as a fallback. If v5 completes successfully, retire/cancel that queued v6 run so it does not consume four more CPU workers unnecessarily. If v5 fails, inspect the exact worker/controller logs and the Git-ref status before allowing v6 to proceed.

**Next decision:** wait for worker 0's strict READY ref or a recorded failure/timeout. Do not manually dispatch another worker or start a second four-worker group while this controller is live.

### Worker status-publisher version note

The active worker run [#51920514655](https://github.com/pirateal/MatrixFlow/actions/runs/51920514655) was dispatched at workflow revision `8fb7100f74234b51ba76d83b906aa1903af16548`. Inspection of the worker workflow at that exact SHA confirms it still creates its READY/FAILED status commit from the feature-branch checkout. It does **not** contain the later main-parent temporary-index publisher.

The later worker workflow revision on `cache-aware-matrixflow-lab` and `main` creates the status commit as a child of `main` and stages only the JSON file under `.matrixflow/staged/`. This avoids carrying feature-branch workflow-file changes in a status-ref push. The active worker cannot receive that later workflow edit after checkout; its READY push must be judged from its own run logs. V6 is configured to dispatch the updated worker workflow if it is needed. Do not infer a push failure merely from the older code path; the current v5 controller lease push did succeed at the same feature-branch revision.

## Root cause from the v5 worker logs: malformed static relay peer ID

Worker [#51920514655](https://github.com/pirateal/MatrixFlow/actions/runs/51920514655) completed its Python/Petals installation, lease checks, and assigned-shard validation, but failed before loading a transformer block.

The decisive log evidence:

- Petals started and reported `This server is accessible via relays`.
- MatrixFlow selected `MFC_RELAY_BOOTSTRAP_MODE=static-tested` and loaded seven configured static relay addresses.
- DHT setup then failed at the seventh address, `/ip4/169.58.130.16/tcp/4001/p2p/12D3KooWGZjwcCwixACHtQJGs6bWbNJvy2TMKRu1p1xGk3yCgY9`.
- The peer ID in that address is 51 characters; the six preceding peer IDs are 52 characters. Multiaddr rejected it with `Inconsistent multihash length 34 != 1055`.
- The failed DHT setup crossed Hivemind's multiprocessing update channel and produced a secondary `StringParseError.__init__() missing 1 required positional argument: 'string'` traceback.
- The worker timed out without a Petals block-range announcement or a `Loaded ... block N` line. No model blocks were loaded in this v5 attempt.

The worker writes both READY and FAILED JSON to the same status-ref name, so the ref's existence alone does not mean READY. The v5 controller correctly fetched the JSON and saw `state: "failed"`. Cleanup removed the status and active lease refs.

### Corrective changes committed

- Removed the malformed `169.58.130.16` relay entry. The six preceding relay addresses remain configured; no replacement peer ID was guessed.
- Added a preflight step in the staged worker and v6 coordinator that parses every configured address with the installed `multiaddr.Multiaddr` implementation and checks that six peer IDs are present and each is 52 characters. This validation has been committed but still needs a successful Actions run.
- Increased the worker's local block-load readiness loop from 20 to 30 minutes.
- Increased the controller's per-worker stage deadline from 25 to 32.5 minutes and its dispatch step limit from 112 to 140 minutes.
- Updated both the default-branch and feature-branch worker workflow copies so subsequent workflow dispatches can use the corrected environment and the main-parent status-ref publisher.

Relevant commits:
- Worker workflow on main: `4a12875c585c880540526848e0c359b520557192`
- Worker workflow on `cache-aware-matrixflow-lab`: `f47912214b987601ff797238191c695548a04e6b`
- v6 controller on `cache-aware-matrixflow-lab`: `ef3c54ccd80a2223eec519f2aa1131ee6d1154b2`

### Retry runs

- The first v6 run [#51922789916](https://github.com/pirateal/MatrixFlow/actions/runs/51922789916) and its worker [#51922920387](https://github.com/pirateal/MatrixFlow/actions/runs/51922920387) were launched from the pre-relay-fix revision. They must not be counted as a test of the fix.
- Cancellation helper run [#51922957963](https://github.com/pirateal/MatrixFlow/actions/runs/51922957963) successfully requested cancellation of the stale controller. A second helper was queued to cancel the stale worker directly.
- Corrected v6 retry [#51922939774](https://github.com/pirateal/MatrixFlow/actions/runs/51922939774) was queued with the fixed controller revision. It is the run to inspect next. It should dispatch the updated worker workflow from the feature branch and perform relay preflight before creating a worker lease.

Do not report successful relay validation, model-block loading, or inference until the corrected run's logs prove those steps.

## Corrected v6 run: worker 0 READY and worker 1 dispatched

Coordinator [#51922939774](https://github.com/pirateal/MatrixFlow/actions/runs/51922939774) passed runtime installation, model/shard preflight, the six-peer relay Multiaddr preflight, and creation of its active Git lease.

Worker 0 [#51923126606](https://github.com/pirateal/MatrixFlow/actions/runs/51923126606) published a status-only Git ref:
`mf-hermes-v6-51922939774-worker-0-ready`

The status JSON was read from the branch and confirmed:

- `state: ready`
- `worker_id: 0`
- `blocks: 0:8`
- `child_run_id: 51923126606`
- CPU: `Intel(R) Xeon(R) 6975P-C`
- READY timestamp: `2026-12-26T08:42:17Z`

The worker readiness gate in the workflow requires the Petals range announcement and a separate `Loaded NousResearch/Hermes-3-Llama-3.1-8B block N` line for every block from 0 through 7 before publishing this marker. This is the first successful v6 stage. Worker 0 remains alive serving its range.

After validating worker 0's READY JSON, the coordinator dispatched worker 1 [#51923346310](https://github.com/pirateal/MatrixFlow/actions/runs/51923346310), assigned blocks `8:16`. Worker 1 has passed checkout, Python setup, and the initial coordinator-lease check; it is installing the pinned Petals runtime. Workers 2 and 3 have not yet been dispatched.

## Separate two-runner MatrixFlow/Hivemind DHT transport test

The IPFS bridge workflow [#51923128995](https://github.com/pirateal/MatrixFlow/actions/runs/51923128995) completed successfully on both runners:

- Both runners established the MatrixFlow libp2p/Petals DHT transport and reported `MFC_PETALS_DHT_BOOTSTRAP=PASS`.
- The transport published relay circuit addresses (`MFC_PETALS_TRANSPORT_CIRCUITS=2` on worker A and `8` on worker B).
- Worker A published a 65,536-byte binary payload and received Worker B's acknowledgement.
- Worker B retrieved all 65,536 bytes, verified the SHA-256 digest, printed `IPFS_BOOTSTRAPPED_PETALS_DHT_BINARY=PASS`, and published its acknowledgement.
- Worker A printed `WORKER_A_RECEIVED_ACK=PASS`.

The workflow's original environment included the seventh relay with the full peer ID ending in `...CgY9q` (52 characters). That spelling successfully parsed; the earlier staged v5 workflow had accidentally omitted the final `q`, making the peer ID only 51 characters. The staged v6 workflow currently uses the six other peers and validates their Multiaddrs before creating a lease. The bridge result independently confirms that relay-based DHT record and binary-payload exchange works between two GitHub-hosted runners. It is a transport/data test, not a model inference benchmark.

The Petals CLI smoke test [#51923128973](https://github.com/pirateal/MatrixFlow/actions/runs/51923128973) also completed successfully, covering pinned Petals/Hivemind imports and both the original and MatrixFlow-patched server command parsers.

The duplicate simultaneous four-worker speed test [#51923128898](https://github.com/pirateal/MatrixFlow/actions/runs/51923128898) and the older tool-inference attempt [#51923128932](https://github.com/pirateal/MatrixFlow/actions/runs/51923128932) were cancelled so they would not consume resources alongside the staged experiment.

**Current inference status:** worker 0's eight-block load is verified through its READY gate; worker 1 is installing; workers 2–3 are not yet started. No complete 32/32 remote-block route, successful transformer inference RPC, generated token, or tokens/second result has yet been recorded.

### v6 progression update: second shard loaded, third dispatched

Worker 1's status JSON is verified on `mf-hermes-v6-51922939774-worker-1-ready`:

- `state: ready`, worker `1`, blocks `8:16`
- child run [#51923346310](https://github.com/pirateal/MatrixFlow/actions/runs/51923346310)
- CPU: `Intel(R) Xeon(R) 6973P-C`
- READY timestamp: `2026-12-26T08:44:31Z`

The strict worker gate has therefore now passed for two independent eight-block ranges: `0:8` and `8:16`. Both worker processes remain in their serving step, watching the coordinator lease.

The coordinator has dispatched worker 2 [#51923557543](https://github.com/pirateal/MatrixFlow/actions/runs/51923557543), assigned blocks `16:24`. It has completed checkout and started Python setup. Worker 3 is not yet dispatched; the controller still advances sequentially.

The successful two-runner DHT binary transfer recorded the SHA-256 digest:
`0bca3b5b2577c1341e7c61a10d9b664333ab04ed8976c8b594a75353dc2fb0ef`
for the 65,536-byte payload retrieved by worker B.

### v6 progression update: third shard loaded, final shard dispatched

Worker 2's status JSON is verified on `mf-hermes-v6-51922939774-worker-2-ready`:

- `state: ready`, worker `2`, blocks `16:24`
- child run [#51923557543](https://github.com/pirateal/MatrixFlow/actions/runs/51923557543)
- CPU: `AMD EPYC 9V74 80-Core Processor`
- READY timestamp: `2026-12-26T08:46:50Z`

The coordinator then dispatched the final worker [#51923832855](https://github.com/pirateal/MatrixFlow/actions/runs/51923832855), assigned blocks `24:32`. At dispatch it had passed checkout, Python setup, and the initial coordinator-lease check, and was installing the pinned Petals runtime.

Three independent worker READY markers now validate all of blocks 0–23. Worker 3 must pass the same relay validation and individual per-block load gate before the controller proceeds to route discovery and inference.

## v6 first full-route inference attempt and relay data cap diagnosis

The corrected v6 coordinator [#51922939774](https://github.com/pirateal/MatrixFlow/actions/runs/51922939774) passed all four worker stages and discovered the complete live route:

- `REMOTE_BLOCK_COVERAGE=32/32`
- `REMOTE_WORKER_COUNT=4`
- `DIRECT_RPC_TEST=PASS`, logits shape `(1, 1, 128256)`, elapsed `4.135866 s`
- A 65,536-byte bidirectional raw echo passed.
- The 262,144-byte, 1 MiB, and 4 MiB raw echo probes failed.
- The first 262,722-byte KV inference request did not arrive intact; the server reported `IncompleteReadError: 114688 bytes read on a total of 262722 expected bytes`, and the cached `InferenceSession` ended with `ConnectionResetError`.
- The server had entered `TransformerConnectionHandler.rpc_inference` and was waiting for the first request. This was a transport truncation before Petals could process the ExpertRequest, not a model-block or route-discovery error.

### Relay v2 limit matches the observed byte boundary

The Hivemind-maintained `go-libp2p-daemon` v0.5.0 module pins `github.com/libp2p/go-libp2p v0.32.1` in its [go.mod](https://github.com/learning-at-home/go-libp2p-daemon/blob/v0.5.0/go.mod). The matching [v0.32.1 relay resources source](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/resources.go) sets `RelayLimit.Data = 1 << 17` (131,072 bytes / 128 KiB) by default, in each direction per relayed connection. Its [relayLimited implementation](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/relay.go#L461-L477) wraps the source stream in `io.LimitReader` and closes the read side when the limit is reached.

The server received 114,688 bytes of a 262,722-byte request. That is exactly 131,072 minus 16,384 bytes, consistent with 16 KiB of earlier traffic having already consumed part of the same relayed connection's inbound allowance. The raw echo trace also showed the 256 KiB test being cut off after 32,768 payload bytes, and the 1 MiB/4 MiB tests after 114,688 bytes. This byte-boundary pattern is strong evidence of the relay's per-direction data budget. The specific remote relay peers may override their default; their negotiated limit has not yet been read directly, so record this as a well-supported diagnosis rather than a confirmed configuration read from each relay.

### Relay-budget-safe inference retry

The next controller is [#51924853446](https://github.com/pirateal/MatrixFlow/actions/runs/51924853446). Its client run is configured to:
- skip the large raw echo probes so diagnostics do not consume the model connections' relay budget;
- use a one-token diagnostic prompt and one-token prefill chunk;
- attempt five generated tokens using the normal cached `InferenceSession` path;
- retain the full 32-block / four-worker route validation and the one-token direct RPC test.

The client added `MF_SKIP_RAW_ECHO_PROBES` support and records the setting in its metrics JSON. The controller sets it to `1` for this retry. This test is intentionally diagnostic and does not validate the expected Hermes tool-call format because the prompt is truncated to one token.

The retry is currently in progress; no cached decode success or tokens/second result should be claimed until its logs show `KV_PREFILL_CHUNK=PASS` and one or more `KV_DECODE_STEP=... RPC=PASS` lines.

## Current verified capability matrix

| Capability | Evidence |
|---|---|
| Four staged CPU workers | All 4 READY status records in v6 run #51922939774 |
| 32 model blocks discovered | `REMOTE_BLOCK_COVERAGE=32/32` |
| Four remote worker peers | `REMOTE_WORKER_COUNT=4` |
| Distributed one-token forward | `DIRECT_RPC_TEST=PASS`, 4.136 s |
| Small relayed binary echo | 65,536 bytes, SHA-256 verified |
| Large relayed stream | Fails at a byte boundary consistent with the 128 KiB relay budget |
| Cached KV prefill/decode | First large request is truncated; retry #51924853446 tests a short prompt under the relay budget |
| Tokens/second | Not yet measured successfully |

## v6 four-worker inference milestone (run #51924853446)

The later v6 run [#51924853446](https://github.com/pirateal/MatrixFlow/actions/runs/51924853446) reached the first complete four-runner serving topology:

- Worker 0 [#51924961403](https://github.com/pirateal/MatrixFlow/actions/runs/51924961403): blocks 0–7, completed successfully.
- Worker 1 [#51925167047](https://github.com/pirateal/MatrixFlow/actions/runs/51925167047): blocks 8–15, completed successfully.
- Worker 2 [#51925466191](https://github.com/pirateal/MatrixFlow/actions/runs/51925466191): blocks 16–23, completed successfully.
- Worker 3 [#51925743327](https://github.com/pirateal/MatrixFlow/actions/runs/51925743327): blocks 24–31, completed successfully.

The coordinator's inference log confirms:
- `ALL_STAGED_WORKERS_READY=4/4`
- `REMOTE_BLOCK_COVERAGE=32/32`, with no missing blocks and four distinct worker names.
- `DIRECT_RPC_TEST=PASS`, returning logits of shape `(1, 1, 128256)`.
- A real `InferenceSession` completed a one-token prefill.
- Two decode tokens were returned successfully: `KV_DECODE_STEP=1` token ID 14924 and `KV_DECODE_STEP=2` token ID 512.

This is the first confirmed execution of the Hermes 3 model over all 32 transformer blocks hosted on four separate GitHub runner jobs, including actual distributed inference RPC and two successful cached decode outputs. It is not yet a completed chat/tool-call generation or throughput benchmark: the diagnostic prompt was truncated to one token, and the next decode request hit an incomplete P2P stream, followed by a broken pipe. The 35-minute client step eventually timed out; no final generated text or reliable tokens/second metric was written.

### Stream-reset correlation

The client opened the four persistent `rpc_inference` streams through these relay routes:

- Blocks 0–7: `194.163.146.3:4001`
- Blocks 8–15: `172.245.224.22:4001`
- Blocks 16–23: `75.119.150.71:4001`
- Blocks 24–31: `194.163.146.3:4001`

At the failing third decode exchange, worker 0 and worker 3 (the two streams routed through `194.163.146.3`) logged stream resets at essentially the same instant (09:08:11.459Z and 09:08:11.451Z). Worker 1 and worker 2 received the client's orderly empty-UID end-of-stream marker and closed their handlers normally. Worker 3's server did not log receipt of the third decode request before its stream reset.

This timing and shared relay route make `194.163.146.3` a strong suspect for the simultaneous stream termination, but it is not proven to be the root cause. The relay may have reset the circuits, or a correlated transport/session timeout may have caused it. Keep this as a hypothesis until a rerun with a different relay selection confirms it.

### Bounded full-prompt follow-up

A new v6 run [#51931342080](https://github.com/pirateal/MatrixFlow/actions/runs/51931342080) was triggered by commit `24198bdb54d8267e057ea77d180b5ff2395435ca`. It changes only the inference diagnostic budget:

- Preserve the full 206-token Hermes tool prompt (`MF_DIAGNOSTIC_PROMPT_TOKENS=0`).
- Use 16-token prefill chunks.
- Request two output tokens, so the session can finish without needing the later stream exchange that failed in the five-token probe.
- Keep raw echo probes disabled to avoid consuming relay connections before inference.

This follow-up is intended to prove a complete short full-prompt generation. It has not yet been verified. Its result must be read from the run logs, not inferred from the previous run.

### Follow-up run #51931342080: worker 0 ready; worker 1 starting

The full-prompt, two-token trial is now active:

- Coordinator [#51931342080](https://github.com/pirateal/MatrixFlow/actions/runs/51931342080) passed package install, model preflight, six-relay preflight, and lease creation.
- Worker 0 [#51931463970](https://github.com/pirateal/MatrixFlow/actions/runs/51931463970) published a READY marker for blocks `0:8`. Its marker records CPU `INTEL(R) XEON(R) PLATINUM 8573C`.
- Worker 1 [#51931689339](https://github.com/pirateal/MatrixFlow/actions/runs/51931689339) has started and passed its lease checks; it is installing the pinned runtime at this check.
- Workers 2 and 3 have not yet been dispatched in this run.

The controller run is pinned to its earlier six-relay workflow revision; worker 0 also started with that earlier revision. The worker workflow was then updated to five relays and the worker preflight now checks for exactly five. The worker 1 run picked up that five-relay workflow revision. This current experiment therefore has a mixed relay configuration and should be treated as a transition test, not the clean five-relay comparison.

A consistent five-relay v6 controller [#51931570125](https://github.com/pirateal/MatrixFlow/actions/runs/51931570125) is queued behind this active controller by the workflow concurrency group. It uses the five-relay list and validates five entries itself; its worker dispatches should use the matching five-relay worker workflow.

### Progress update for full-prompt run #51931342080

Worker 1 has now published READY for blocks `8:16` (child run [#51931689339](https://github.com/pirateal/MatrixFlow/actions/runs/51931689339)). Worker 2 has been dispatched as [#51931924642](https://github.com/pirateal/MatrixFlow/actions/runs/51931924642) and is installing its pinned CPU runtime. At this check the coordinator has two validated READY status refs and is waiting on worker 2.

The client cleanup path has also been corrected in commit `a0ac268aaad5f5157f5e4a077d36d397f6f81ca5` in `run_client_hermes3_four_worker_speed.py`: the active route manager and DHT are now shut down in a top-level `finally` block, with explicit shutdown markers. Previously, cleanup ran only after successful generation. An inference exception could leave Petals background services alive and keep the workflow step hanging until its 35-minute timeout. The queued consistent five-relay controller will pick up this client change; the already-running coordinator has the earlier checkout.

The same run has now advanced through worker 2:
- Worker 2 [#51931924642](https://github.com/pirateal/MatrixFlow/actions/runs/51931924642) published READY for blocks `16:24`.
- Worker 3 [#51932147502](https://github.com/pirateal/MatrixFlow/actions/runs/51932147502) has been dispatched for blocks `24:32`.
- The coordinator is still at the sequential dispatch gate. It will start inference only after worker 3's READY marker.

The relay/client follow-up has been consolidated into a clean queued controller:
- [#51932212903](https://github.com/pirateal/MatrixFlow/actions/runs/51932212903), queued behind #51931342080.
- Five static relays, excluding the relay that correlated with the pair of simultaneous resets.
- Full prompt, 16-token prefill chunks, two generated tokens.
- `MF_SKIP_TOOL_VALIDATION=1`: the test checks that tokens are generated but does not falsely claim a two-token output is a complete structured tool call.
- The client script includes guaranteed manager/DHT cleanup in `finally`.

The earlier queued five-relay controller [#51931570125](https://github.com/pirateal/MatrixFlow/actions/runs/51931570125) was superseded/cancelled by the later run after the client cleanup and generation-only changes were committed.

#### Runner hardware recorded by the READY markers

For [coordinator #51931342080](https://github.com/pirateal/MatrixFlow/actions/runs/51931342080), the four independent worker markers record:

| Worker | Blocks | CPU | READY time (UTC) |
|---:|---:|---|---|
| 0 | 0:8 | Intel Xeon Platinum 8573C | 10:00:21 |
| 1 | 8:16 | Intel Xeon Platinum 8370C | 10:02:31 |
| 2 | 16:24 | AMD EPYC 7763 64-Core | 10:04:39 |
| 3 | 24:32 | Intel Xeon Platinum 8573C | 10:06:37 |

Each marker has a distinct boot ID and child workflow run ID. All four READY refs are present, and the coordinator has completed its sequential worker-dispatch step. The client inference step is currently running; its final result has not yet been observed.

## Full-prompt prefill transport diagnosis: run #51931342080

The full-prompt follow-up [#51931342080](https://github.com/pirateal/MatrixFlow/actions/runs/51931342080) completed with failure. It confirmed all four workers and all 32 blocks, but the KV-cache path failed on the first prefill chunk.

Confirmed log facts:

- Full Hermes tool prompt: `PROMPT_TOKENS=206`; prompt truncation was OFF.
- All 32 blocks were online across four distinct workers.
- A one-token direct distributed forward succeeded: logits `(1, 1, 128256)`, 4.056352 seconds.
- KV session requested a 16-token prefill chunk, 13 chunks total, and two output tokens.
- The first prefill request was serialized to 262,722 bytes and sent to worker 0.
- Worker 0 received only 98,295 of the expected 262,722 bytes before its incoming P2P stream reset (about 94 KiB received).
- The other workers had not yet received that first sequential prefill operation.
- The client then timed out waiting for the response after 120 seconds. No `KV_PREFILL_CHUNK` completed, no decode step ran, no token was generated, and no throughput metric was written.

This narrows the immediate failure to transfer of the large first KV-prefill request to the first block server. It is not a missing-block or model-load failure. The client does explicitly chunk low-level writes into 16 KiB pieces and drains after each, but the 262,722-byte protobuf payload still suffered a mid-stream reset. The responsible network component is not yet proven: it could be the selected relay/circuit, peer-side stream handling, or a lower-level size/backpressure issue.

### Four-token prefill experiment

A new controller [#51933123282](https://github.com/pirateal/MatrixFlow/actions/runs/51933123282) is queued behind the current five-relay run. It keeps the full 206-token prompt and the two-token generation-only check, but reduces `MF_PREFILL_CHUNK_TOKENS` from 16 to 4. This should reduce each activation request to roughly one quarter of the previous payload size (the exact serialized byte count will be logged). The goal is to distinguish a large-message transport failure from a more general streaming failure. No success is claimed until every prompt chunk and both output tokens pass.

The currently active clean five-relay run is [#51932212903](https://github.com/pirateal/MatrixFlow/actions/runs/51932212903); it was dispatched before the four-token change and still uses 16-token prefill. Its workers should be allowed to finish their single test before the queued four-token controller starts.


## Dedicated high-capacity Circuit Relay v2 implementation (2026-12-26)

A standalone relay server has been added at [relay-server](./relay-server/README.md). It uses the same pinned go-libp2p v0.32.1 family as the Hivemind p2pd dependency used by the workers, but raises the Circuit Relay v2 per-direction, per-circuit byte allowance from the library default to a configurable 256 MiB. Defaults are 45 minutes per circuit, 16 concurrent circuits per peer, and a 32 KiB relay copy buffer.

Operational safeguards:
- The relay loads an Ed25519 private identity from `matrixflow-relay-key.bin`, creating it on first launch. The peer ID remains stable only while this file is retained on persistent storage.
- An explicit peer allow-list is required through `-allow-peers` or `MATRIXFLOW_RELAY_ALLOW_PEERS`. The coordinator and each worker that can be a source or destination must be listed. `*` is an explicit allow-all opt-in and should only be used for a controlled test.
- Public reachability is opt-in with `-force-public`. TCP 4001 and UDP/QUIC 4001 must be forwarded to the server, and the advertised public IPv4 address must be correct.
- The Windows launcher prompts for the public IP and peer allow-list and starts the relay with public reachability explicitly enabled. Keep the identity key private and backed up.

The first CI build caught an incorrect assignment of the two return values from `crypto.GenerateEd25519Key`; this was corrected to retain the private key. The unit tests now cover explicit ACL policy, source-and-destination access checks, relay identity persistence/file permissions, public TCP/QUIC address construction, and rejection of a private advertised IP. The latest relay CI run [#51934799675](https://github.com/pirateal/MatrixFlow/actions/runs/51934799675) completed successfully end to end. `go test ./...` and `go vet ./...` passed, including a live in-process Circuit Relay v2 integration test: two client peers used the relay under the configured ACL, transferred 5.5 MiB over one circuit, and verified the echoed payload with SHA-256. Both Linux AMD64 and Windows AMD64 cross-builds passed and uploaded `matrixflow-relay-linux-amd64` and `matrixflow-relay-windows-amd64.exe` as Actions artifacts. The artifact retention expiry is 2027-01-09.

**Deployment boundary:** a successful CI build only proves that the relay program compiles and its unit tests pass. GitHub-hosted Actions runners are ephemeral and do not provide the persistent, inbound-reachable server required for this relay. The binary still needs to run on a persistent host with the identity file retained. The current Hermes v6 controller still uses the configured static external relays; it has not yet been switched to this new relay.

**Next validation sequence after deployment:**
1. Capture the relay's peer ID and TCP/QUIC multiaddresses, then verify that the four model workers and the coordinator can reserve/connect through it under the allow-list.
2. Run sustained binary echo tests above the old threshold (256 KiB, 1 MiB, and 4 MiB) in both directions over the same circuit, checking full byte counts and SHA-256.
3. Only after transport passes, put the relay address into both controller and worker `MFC_STATIC_RELAY_ADDRESSES` lists and retry the full-prompt Hermes path. Require all 32 blocks, a complete full-prompt prefill, multiple decode steps, generated text, and a recorded tokens/second measurement before calling distributed generation successful.

## Relay data-limit diagnosis and custom MatrixFlow relay

The v0.32.1 libp2p source used by the pinned Hivemind p2pd runtime sets Circuit Relay v2 defaults to:
- `RelayLimit.Data = 1 << 17` = 131,072 bytes (128 KiB) per direction, per relayed connection.
- `RelayLimit.Duration = 2 minutes`.

The forwarding path enforces this with `io.LimitReader`; once the byte count reaches the limit, it calls `CloseRead` on that side of the circuit. This is a cumulative circuit budget, not a per-message maximum. References:
- [v0.32.1 relay resource defaults](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/resources.go)
- [v0.32.1 relay forwarding implementation](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/relay.go)
- [pinned Hivemind go-libp2p-daemon dependency](https://github.com/learning-at-home/go-libp2p-daemon/blob/v0.5.0.hivemind1/go.mod)

The experiment produced the following evidence:
- Run [#51931342080](https://github.com/pirateal/MatrixFlow/actions/runs/51931342080): the first 16-token KV-prefill protobuf was 262,722 bytes. Worker 0 read 98,295 bytes before the P2P stream reset, then the client timed out. There was no completed prefill chunk or generated token.
- Run [#51932212903](https://github.com/pirateal/MatrixFlow/actions/runs/51932212903): the same 16-token, 262,722-byte first request failed again even after the public relay list was reduced to five and the suspected relay was removed. This confirms that removing that one relay alone was not enough.
- The 128 KiB default is therefore a strong root-cause candidate for the partial reads. It is not yet proven that every configured public relay uses this default; the custom relay test will provide a controlled comparison.
- Splitting into smaller prefill chunks may change the observed point of failure, but it cannot raise a cumulative per-circuit limit if all chunks reuse the same relay circuit.

### MatrixFlow high-capacity Relay v2 server

Added under `experiments/petals-eight-worker/relay-server/`:
- Go/libp2p v0.32.1 Circuit Relay v2 server.
- Bounded 256 MiB allowance per direction per circuit and 45-minute circuit lifetime.
- Persistent Ed25519 peer identity stored locally in `matrixflow-relay-key.bin`.
- Explicit peer allow-list required by default; wildcard access must be requested deliberately.
- TCP and QUIC/UDP listeners (default port 4001), public-address advertising, hole-punching support, and a Windows batch launcher.
- README covers port forwarding, CGNAT, ACL, relay bandwidth and identity-key precautions.

Build/test verification:
- Relay CI run [#51934523872](https://github.com/pirateal/MatrixFlow/actions/runs/51934523872): Go tests/vet passed; Linux amd64 and Windows amd64 builds passed.
- Repeat run [#51934559614](https://github.com/pirateal/MatrixFlow/actions/runs/51934559614): Go tests/vet and both builds also passed.
- Windows binary artifact: [matrixflow-relay-windows-amd64.exe](https://github.com/pirateal/MatrixFlow/actions/runs/51934559614/artifacts/17906338389).
- Linux binary artifact: [matrixflow-relay-linux-amd64](https://github.com/pirateal/MatrixFlow/actions/runs/51934559614/artifacts/17906966101).

The relay has only been compiled and tested in CI. It is **not running or publicly reachable yet**. Hosting it requires a machine with a public IPv4 address (or a VPS), TCP 4001 and UDP 4001 forwarded/allowed, and a peer allow-list containing the coordinator and every worker peer identity. If running behind CGNAT, ordinary home-router port forwarding will not provide inbound reachability. The current worker identities are ephemeral, so the clean long-term integration still needs a method to distribute the permitted peer IDs to the relay before workers reserve circuits. Do not solve that by leaving an open public relay enabled permanently.

### Current smaller-prefill experiment

Run [#51933123282](https://github.com/pirateal/MatrixFlow/actions/runs/51933123282) is the four-token prefill comparison. It has passed coordinator preflight and all four independent workers have now published READY markers for `0:8`, `8:16`, `16:24`, and `24:32`. The coordinator has started the route-discovery and cached-decode benchmark step. Its result is not yet available; no successful full-prompt generation or throughput result should be claimed until the logs or metrics artifact confirm it.


## Current staged Hermes v6 status at relay validation checkpoint (2026-12-26)

Coordinator [#51933123282](https://github.com/pirateal/MatrixFlow/actions/runs/51933123282) remains in progress. All four READY refs are present for workers 0–3, covering the complete `0:32` transformer-block range. The coordinator has completed the sequential dispatch gate and is running `Discover all 32 blocks and benchmark cached decode`. The coordinator log is not yet available while the job is active, so remote route coverage, prefill completion, generated tokens, and tokens/second remain unverified. This run still uses the existing five-entry static relay list; the newly built high-capacity relay is not yet deployed or configured in the controller/workers.


### Windows first-host deployment preparation

The Windows launcher and firewall helpers are now included:
- `install-relay-firewall.bat` adds inbound TCP 4001 and UDP 4001 rules (must be run as Administrator).
- `remove-relay-firewall.bat` removes those two named rules.
- `start-relay-windows.bat` prompts for the public IPv4 and explicit relay peer allow-list, then starts the relay. Keep the console and the `matrixflow-relay-key.bin` file persistent.
- The relay README now describes router forwarding and a CGNAT check. A public IPv4 shown by an IP-check site is not enough by itself: compare it with the router's WAN IPv4. If the WAN address is in `100.64.0.0/10`, RFC1918 space, or differs from the public address, the home router is behind upstream NAT and a VPS is the better host.

The packaging workflow is being updated to produce a single `matrixflow-relay-windows-deployment` artifact containing the executable, launcher, firewall scripts, and README. CI run [#51935279903](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903) has passed its test job; its Linux/Windows build jobs are pending at this checkpoint.

**Important peer-identity caveat:** the staged GitHub runners are ephemeral, so worker peer IDs can change between workflow runs. The relay's allow-list must contain the active coordinator/worker peer IDs for the run that will use it. Do not leave `*` enabled as a permanent workaround. The integration wiring must arrange safe allow-list distribution/refresh before the workers are switched to the home relay.


Windows deployment bundle CI run [#51935279903](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903) has now passed the package tests, `go vet`, both cross-builds, and the Windows bundle assembly. Its artifacts are `matrixflow-relay-windows-deployment` (includes the executable and three Windows batch/README files), `matrixflow-relay-windows-amd64.exe`, and `matrixflow-relay-linux-amd64`. Artifact IDs: `17906104356`, `17907221145`, and `17906914075` respectively; they expire 2027-01-09.

## Latest relay verification and full-prompt test status (2026-12-26)

### Relay CI #51935279903: full integration test and deployment package

The latest [relay build run #51935279903](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903) completed successfully:
- `go test ./...` and `go vet ./...` passed.
- Linux AMD64 build passed.
- Windows AMD64 build passed.
- Windows deployment bundle assembly and upload passed.
- The test suite includes `TestHighCapacityRelayCarriesMoreThan128KiBOnOneCircuit`. It starts three real in-process libp2p hosts (source, destination and relay), applies the peer ACL, reserves a relay slot, asserts the advertised data allowance is greater than its payload, sends 5,505,024 bytes (256 KiB + 1 MiB + 4 MiB) over one circuit, echoes the payload, then verifies exact length and SHA-256 equality.
- The same-circuit transfer test passed in CI. This verifies the custom relay's configured limit and actual forwarding path in the pinned library build; it does not prove external GitHub runner connectivity until a relay is deployed and reached over the public network.

Artifacts from run #51935279903:
- [Windows deployment bundle](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903/artifacts/17906104356) — includes the executable, start launcher, firewall install/remove scripts, and README.
- [Windows AMD64 executable](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903/artifacts/17907221145).
- [Linux AMD64 executable](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903/artifacts/17906914075).
- Artifacts are scheduled to expire 2027-01-09.

The relay README now points to the latest Windows bundle and documents the 5,505,024-byte test and its external-deployment limitation.

### Four-token prefill test #51933123282

The four-token run has all four workers READY, and its client step started at 2026-12-26 10:33:24 UTC. The latest status check still showed the client step in progress. GitHub does not provide the job log download until the job has completed, so no four-token prefill/decode result is yet recorded here. Do not infer success from the READY markers or from the custom relay's isolated integration test.

The current worker topology is still using the five public static relays. It has not yet been switched to the new MatrixFlow relay, which needs to be hosted on a persistent publicly reachable machine and integrated with the run-specific worker peer allow-list.
