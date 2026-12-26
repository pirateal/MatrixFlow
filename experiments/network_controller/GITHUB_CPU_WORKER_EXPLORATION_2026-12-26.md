# MatrixFlow GitHub CPU Worker Exploration — 2026-12-26

## Purpose

Explore how far MatrixFlow can use disposable GitHub-hosted Linux CPUs as a coordinated compute pool, including peer networking, Kubernetes, public web serving, and sharded model inference.

## Confirmed capabilities

### Cross-runner networking

- Two independent GitHub-hosted Linux runners exchanged authenticated MatrixFlow UDP traffic through the MFC1 relay.
- Separate runner TUN endpoints were verified at `10.240.0.1` and `10.240.0.2`.
- A TCP test completed eight concurrent streams with 512 KiB in each direction and matching SHA-256 checks.
- Eight-worker bidirectional mesh workflow passed: [run 51906592601](https://github.com/pirateal/MatrixFlow/actions/runs/51906592601).
- TCP/TUN relay workflow passed: [run 51906592637](https://github.com/pirateal/MatrixFlow/actions/runs/51906592637).
- NAT relay workflow passed: [run 51906592652](https://github.com/pirateal/MatrixFlow/actions/runs/51906592652).

These results prove real cross-runner network communication. They do not imply that GitHub-hosted machines themselves are persistent after their jobs finish.

### Two-runner Kubernetes and web workload

Run [51907151957](https://github.com/pirateal/MatrixFlow/actions/runs/51907151957) passed:

- Two independent GitHub Linux machines joined one K3s cluster over MatrixFlow.
- Alice was the control-plane node; Bob was the worker.
- The MatrixFlow cube deployment reached `1/1 Running` on Bob.
- A temporary Cloudflare HTTPS tunnel served the page and its expected title was verified.

The public Quick Tunnel URL was temporary and expired when the workflow ended. This was a successful deployment test, not permanent hosting.

A later seven-minute viewing-window attempt, [run 51908044001](https://github.com/pirateal/MatrixFlow/actions/runs/51908044001), again brought both Kubernetes nodes to Ready and deployed the cube on Bob. Public verification then failed because the generated Quick Tunnel hostname did not resolve during the curl check. The rendezvous issue is [#405](https://github.com/pirateal/MatrixFlow/issues/405). No live cube URL was published by that run.

## Eight-worker Hermes 3 8B experiment

Run [51906554786](https://github.com/pirateal/MatrixFlow/actions/runs/51906554786) successfully completed its model/config/tokenizer/shard preflight and started several CPU block servers, but distributed inference failed its route-coverage check.

Observed route snapshot:

- 32 expected transformer blocks.
- Six online worker peers.
- Missing blocks `0–3` and `8–11`, corresponding to worker 0 and worker 2.
- Those workers logged `MFC_IPFS_DHTNODE_SETUP_ERROR=BinaryParseError: Invalid binary MultiAddr protocol 280: Unknown Protocol`.

The Python multiaddr version pinned by this Petals/Hivemind stack does not recognize newer libp2p address protocols. Protocol code 280 is WebRTC Direct; code 281 is WebRTC. The compatibility shim previously registered WebTransport (465) and certhash (466), but omitted 280/281.

## Fix committed for validation

Commit [14fbbd4](https://github.com/pirateal/MatrixFlow/commit/14fbbd4838fe1e0300c1fc2a8179b7d65af8521f):

- Adds compatibility registry entries for WebRTC Direct (280) and WebRTC (281).
- Retains WebTransport (465) and certhash (466).
- Adds string and binary round-trip checks for a representative WebRTC Direct multiaddr.
- Emits `MFC_MULTIADDR_COMPAT=PASS codes=280,281,465,466` only after those checks pass.

The following workflows were queued by this commit and must complete before treating the fix as validated:

- [IPFS bootstrap bridge test](https://github.com/pirateal/MatrixFlow/actions/runs/51909239635)
- [Petals CLI smoke test](https://github.com/pirateal/MatrixFlow/actions/runs/51909239672)
- [Hermes 3 8B eight-worker test](https://github.com/pirateal/MatrixFlow/actions/runs/51909239696)

## Compatibility patch validation

The follow-up two-runner bridge test completed successfully: [run 51909239635](https://github.com/pirateal/MatrixFlow/actions/runs/51909239635).

- Both independent runners installed the pinned Petals/Hivemind stack and started the MatrixFlow DHT adapter.
- Both parsed the modern multiaddr set and announced relay circuits (7 on worker A, 5 on worker B).
- Worker A published a 65,536-byte binary payload through the Hivemind DHT.
- Worker B retrieved the complete payload and verified SHA-256:
  `0bca3b5b2577c1341e7c61a10d9b664333ab04ed8976c8b594a75353dc2fb0ef`.
- Worker B published an acknowledgement and Worker A received it.
- Both jobs completed successfully.

This is stronger than a DHT peer-count check: it verifies cross-runner binary data transfer and an acknowledgement through the Petals/Hivemind DHT path after the multiaddr compatibility fix.

The Petals CLI smoke test also completed successfully: [run 51909239672](https://github.com/pirateal/MatrixFlow/actions/runs/51909239672). Hermes 3 8B model preflight and adapter imports passed in [run 51909239696](https://github.com/pirateal/MatrixFlow/actions/runs/51909239696); the distributed generation and eight worker jobs were then launched and remain to be verified.

## Kubernetes tunnel retry improvement

Commit [8c3f73](https://github.com/pirateal/MatrixFlow/commit/8c3f738e80a912e0ad56a71321782b110bddcae3) changes the cube demo's public URL verification to retry transient DNS, connection, and HTTP failures after Cloudflare Quick Tunnel announces its hostname. The new verification also checks that the tunnel process is still alive. Validation is running in [run 51909290498](https://github.com/pirateal/MatrixFlow/actions/runs/51909290498).

## Worker-pool architecture findings

A practical GitHub-only compute pool can be continuously replenished, but it is a succession of temporary jobs, not persistent machines:

1. A scheduler assigns bounded tasks to Linux runner jobs.
2. Workers register their run ID, role, capabilities, and heartbeat with MatrixFlow.
3. The controller assigns work with leases and timeouts.
4. Workers checkpoint durable state and upload results/artifacts.
5. Failed or expired leases return to the queue.
6. Replacement jobs take over unfinished work.

Keep model shards, checkpoints, task state, and artifacts outside runner-local disks. A running worker's RAM, process, and TCP connections cannot be handed directly to its replacement.

For reliable always-on services, use a persistent host for the MatrixFlow controller, queue, storage, and public endpoint; use GitHub-hosted CPUs as burst workers.

## Next experiments

1. Validate the multiaddr compatibility patch on the two-worker bridge test.
2. Confirm the eight-worker Hermes swarm reaches 32/32 online blocks before testing generation.
3. If the two-worker bridge passes but individual eight-worker jobs still fail, isolate worker startup with a two-worker model shard before scaling again.
4. Harden the Kubernetes Quick Tunnel check to retry transient DNS failures and publish a URL only after an external HTTP content check succeeds.
5. Prototype a leased task queue with worker heartbeats, retry counts, and checkpoint/result artifacts.
6. Benchmark 2, 4, and 8 workers separately for model fit, first-token latency, tokens/sec, CPU/RAM, and network bytes.

## Acceptance rules

- A worker process starting is not proof of a model shard being online.
- DHT membership is not proof of a usable activation-data path.
- A pod running inside Kubernetes is not proof that the public site is reachable.
- A workflow passing preflight is not proof of generated tokens.
- Record the exact run, worker count, block coverage, generated output, and hashes before declaring a distributed inference milestone.


## Eight-worker Hermes 3 8B: first full route, first decode failure — 26 December 2026

Run [#51909239696](https://github.com/pirateal/MatrixFlow/actions/runs/51909239696) completed the model preflight successfully. Its client then discovered all **32/32 remote transformer blocks across eight distinct named workers**. The route initially appeared with four blocks missing while workers were still registering, then converged to complete coverage. The tokenizer produced the expected 206-token Hermes tool prompt.

The first `InferenceSession` decode RPC did not return a token. The client-side stack ended with:

```text
ConnectionResetError: [Errno 104] Connection reset by peer
```

The input-queue trace showed the first request for blocks 0–3 being yielded, but that marker occurs before Hivemind opens/writes the actual libp2p inference stream. Consequently, this run proves discovery and route coverage, not a successful forward or generation. No tool call was generated or parsed.

The client job failed while its eight worker sibling jobs remained in their timed serving step. This exposed a scheduler inefficiency: a failed client does not currently signal the matrix workers to release their CPUs early. Worker jobs are still bounded by their own 22-minute serving timeout, but they can waste runner capacity after the client has stopped. A future coordinator/lease or completion-signal should stop idle workers promptly.

### Follow-up diagnostic patch

Commit [fbda7b3](https://github.com/pirateal/MatrixFlow/commit/fbda7b3770888e44c1f704088d35dd645e424ecb) updates `run_client_hermes3_tool.py` in two ways:

1. Adds tracing at the actual P2P inference stream boundaries: stream open, `ExpertRequest` write, and `ExpertResponse` receive. This should show whether the reset occurs while opening the stream, transmitting the request, or waiting for the worker response.
2. Adds a one-token ordinary Llama forward before the KV-cache generation session. This separates the unary remote-forward path from the bidirectional `rpc_inference` stream path.

The diagnostic retry is workflow run [#51909788638](https://github.com/pirateal/MatrixFlow/actions/runs/51909788638). At the time of this report update it is pending; its results are not yet known. The previous failure remains open and must not be counted as an eight-worker inference pass.


### All-eight worker-side RPC trace — 26 December 2026

The worker log artifacts from run [#51909239696](https://github.com/pirateal/MatrixFlow/actions/runs/51909239696) were retrieved and inspected individually:

| Worker | Blocks loaded | Inference handler |
|---|---:|---|
| worker-0 | 0–3 | Entered, then CancelledError |
| worker-1 | 4–7 | Entered, then CancelledError |
| worker-2 | 8–11 | Entered, then CancelledError |
| worker-3 | 12–15 | Entered, then CancelledError |
| worker-4 | 16–19 | Entered, then CancelledError |
| worker-5 | 20–23 | Entered, then CancelledError |
| worker-6 | 24–27 | Entered, then CancelledError |
| worker-7 | 28–31 | Entered, then CancelledError |

For every worker, the trace contained `MFC_SERVER_RPC_INFERENCE=ENTER`, followed by `MFC_SERVER_RPC_INFERENCE=TERMINATED type=CancelledError` and `MFC_SERVER_RPC_INFERENCE=EXIT`. No worker emitted `MFC_SERVER_RPC_INFERENCE=RESPONSE`.

This establishes that the first inference stream was dispatched to all eight Petals server handlers; the remote handlers were then cancelled before emitting their first response. Combined with the client-side `ConnectionResetError`, the fault is now narrowed to stream execution/response handling after server dispatch. It is **not** explained by missing peers, absent model blocks, or a failure to reach the server handler. The exact initiating cause is still unknown; the cancellation may be downstream of the client's initial transport/protobuf error.

### Next controlled diagnostic and worker lifecycle

- Commit [fbda7b3](https://github.com/pirateal/MatrixFlow/commit/fbda7b3770888e44c1f704088d35dd645e424ecb) added client-side traces around libp2p stream opening, request protobuf transmission and response protobuf reception, plus a one-token ordinary Llama forward before KV-cache decoding.
- Its first workflow attempt [#51909788638](https://github.com/pirateal/MatrixFlow/actions/runs/51909788638) was cancelled before preflight completed. A shared client-file push triggered both 3B and 8B Hermes workflows, whose branch-level concurrency groups can cancel each other.
- Commit [19edc4e](https://github.com/pirateal/MatrixFlow/commit/19edc4e9f5a6248b25666a920e71a8ff224f2f60) adds the existing worker supervisor to the 8B workflow. Worker jobs now have read-only Actions status access and are intended to stop the model server when the exact inference-client job completes, then upload their server logs. Preflight also runs the supervisor unit tests.
- The isolated 8B workflow retry is [#51910076712](https://github.com/pirateal/MatrixFlow/actions/runs/51910076712). At this report update, its preflight is still running; no new forward or token-generation result has been recorded.

Acceptance remains unchanged: successful direct remote forward, successful cached decode responses, generated output and parsed tool-call validation are all required. Eight workers loading layers and reaching the inference handler is meaningful transport progress, but it is not a distributed inference pass.



## Worker auto-shutdown integration — 26 December 2026

The Hermes eight-worker workflow previously left all eight Petals server jobs running until their individual timeouts after the inference client had already failed. MatrixFlow already had a reusable supervisor in `experiments/petals-eight-worker/run_worker_supervised.py`; it polls the GitHub Actions jobs API and stops its child process group when the named inference client reaches a completed state, whether success or failure. It also has a hard maximum runtime and graceful-to-forceful shutdown.

Commit [19edc4e](https://github.com/pirateal/MatrixFlow/commit/19edc4e9f5a6248b25666a920e71a8ff224f2f60) integrates that supervisor into the eight-worker Hermes workflow:

- Adds the minimal `actions: read` permission alongside `contents: read`.
- Supplies the worker jobs with the workflow token and exact distributed-client job name.
- Runs the existing supervisor around each Petals model-server process, polling every five seconds and enforcing a 21-minute maximum.
- Retains per-worker logs as workflow artifacts.
- Adds supervisor syntax compilation and its unit tests to preflight.

This is a scheduling/resource-efficiency improvement, not an inference fix. It should release hosted CPU workers shortly after the client completes instead of consuming the remaining worker timeout. The new validation/inference attempt is [#51910076712](https://github.com/pirateal/MatrixFlow/actions/runs/51910076712); its preflight was installing the pinned Petals runtime when this note was written. The supervisor tests and the eight-worker diagnostic must pass before claiming this integration is validated.

### Current evidence boundary

- Confirmed: two-runner Petals/Hivemind DHT binary transfer with matching SHA-256 and reverse acknowledgement.
- Confirmed: the Hermes 3 8B client can discover 32/32 remote blocks from eight different worker peers.
- Confirmed: all eight workers loaded their assigned four-layer shard and entered the first server-side inference handler in run #51909239696.
- Not confirmed: successful 8B prefill, any generated token, a valid tool-call parse, or a successful multi-worker inference session.
- The next diagnostic uses a one-token ordinary Llama forward before the cached session and traces the real P2P stream open, request write and response read. This will distinguish ordinary remote-forward failure from the KV-cache stream failure.


## Durable MatrixFlow task queue prototype — 26 December 2026

The existing MFC1 controller uses bounded in-memory mailboxes. That is useful for live relay messages, but a controller restart loses messages that have not been acknowledged. To explore a persistent compute/control plane without changing the established MFC1 message protocol, a transport-neutral SQLite queue has been added:

- experiments/network_controller/durable_task_queue.py
- experiments/network_controller/test_durable_task_queue.py

The queue is file-backed and uses SQLite WAL with full synchronous commits. It provides:

1. Idempotent task submission by stable task ID, with conflicting ID reuse rejected.
2. Atomic task claims serialized by BEGIN IMMEDIATE.
3. Per-claim fencing tokens so an old worker cannot complete work after its lease has expired and another worker has reclaimed it.
4. Lease heartbeats and explicit expiry recovery.
5. Bounded retry attempts, delayed requeue and terminal failure state.
6. Binary input and result persistence with SHA-256 digests.
7. Queue-level status counters.

**GitHub validation:** [run #51910426553](https://github.com/pirateal/MatrixFlow/actions/runs/51910426553) passed the complete network-controller suite: **41 tests in 1.59 seconds**, including all nine new durable queue tests. The tests cover restart persistence, duplicate submission, simultaneous worker claims, heartbeat renewal, lease expiry, stale-worker rejection, retry exhaustion, delayed availability, payload bounds and queue statistics.

### Integration boundary

This is a validated standalone storage/queue engine, not yet an endpoint in controller.py. The next integration step is to expose restricted task-submit, claim, heartbeat, complete and fail operations over authenticated MFC1 identities, while preserving the existing default-deny recipient ACLs. Task payloads should remain bounded binary frames, and worker results should be acknowledged only after the durable result transaction commits.

The queue is not a persistent GitHub-hosted runner. It provides the durable task state that can coordinate temporary GitHub CPU workers, or later workers connected to a persistent MatrixFlow control host.


### Failed diagnostic startup and correction — 26 December 2026

The first framed-echo run [#51910982273](https://github.com/pirateal/MatrixFlow/actions/runs/51910982273) failed before worker model loading. All eight worker log artifacts showed the same debug-wrapper regression: the shared compatibility adapter selected `/unix//tmp/hivemind-...` for the runner's older codec, then the copied debug wrapper forced `/unix/%2Ftmp/hivemind-...` and rejected its own decoded path. No raw stream payload or KV-cache request was tested in that run.

The new wrapper preserves the adapter's selected path and validates both single-slash and double-slash absolute `/tmp` forms. Its import and path assertion are now part of the Hermes workflow preflight, so another eight-worker launch cannot proceed with this mismatch.


## Hermes 3 8B: first successful eight-worker KV-cache token generation — 26 December 2026

Run [#51911768682](https://github.com/pirateal/MatrixFlow/actions/runs/51911768682) passed all ten jobs: model preflight, the client and all eight CPU workers.

The client reached complete **32/32 remote block coverage across eight distinct workers**. It then performed:

- One-token distributed forward: logits shape `(1, 1, 128256)`, 5.77 seconds.
- KV-cache decode step 1: PASS, token ID 14924.
- KV-cache decode step 2: PASS, token ID 512.
- Generated-token count: 2.
- Measured end-to-end generation rate in this diagnostic: approximately **0.20 tokens/second**.
- The diagnostic output began `Question:`; tool-call parsing was intentionally skipped, so this is not yet a successful Hermes tool-use/conversation-quality test.

This is the first verified run in this experiment that completes actual cached token generation through the eight-worker Petals/Hivemind route. The previous connection reset was traced to an invalidly annotated stream-handler wrapper introduced by diagnostics. Preserving the exact `AsyncIterator[ExpertRequest] -> AsyncIterator[ExpertResponse]` annotations restored handler registration and the full request/response exchange. The successful run also confirms the worker auto-shutdown supervisor stopped all eight worker jobs after the client completed.

### Raw stream size probe

The same run sent raw echo payloads to worker 0. A **64 KiB** payload returned with an exact SHA-256 match in about 2.24 seconds. Larger probes at **256 KiB, 1 MiB and 4 MiB** reset with `ConnectionResetError`. Therefore, the transport's large-message limit remains a separate issue. It did not prevent the smaller approximately 16.8 KiB ExpertRequest protobufs and 16.4 KiB ExpertResponse protobufs required by this minimal two-token inference from passing.

Next inference work: increase generated tokens gradually, restore a real Hermes prompt, validate decoded text and tool-call formatting, and measure repeatable throughput. The current two-token diagnostic proves the distributed decode path, not useful model quality or acceptable speed.

## MVTCP cross-runner tunnel health validation — 26 December 2026

Run [#51911510871](https://github.com/pirateal/MatrixFlow/actions/runs/51911510871) passed the gateway, Bob, Alice and cleanup jobs. The gateway checked that the Cloudflare Quick Tunnel process remained alive and verified the public `/health` response before publishing its URL. Both remote agents then connected and the cross-runner TUN/UDP exchange passed. This distinguishes a dead Cloudflare Error 1033/530 endpoint from a MatrixFlow packet-path failure.

## Authenticated durable compute queue and eight-runner experiment

The optional SQLite task queue is now connected to the MFC1 controller. Admin-only operations submit work and retrieve results; workers are authenticated by individual GitHub OIDC audiences and are allowed only the claim, heartbeat, complete and fail operations. Binary task/result frames carry SHA-256 metadata and use fencing-token leases. Queue storage remains disabled unless explicitly configured.

GitHub run [#51911953373](https://github.com/pirateal/MatrixFlow/actions/runs/51911953373) passed **52 tests**, including the eight-thread queue-drain test, queue restart/reclaim cases, HTTP task API integration and explicit multi-run OIDC authorization. The queue tracks `completed_by` so a coordinator can verify that all intended worker identities contributed.

The first genuine separate-host experiment is [#51912324230](https://github.com/pirateal/MatrixFlow/actions/runs/51912324230). Its bootstrap/controller started, the controller created a SQLite queue, and all eight GitHub-hosted worker jobs authenticated with unique identities and posted their READY markers. The coordinator released START for 64 binary tasks of 64 KiB each. At the time of this report update, task completion and per-worker result verification were still in progress; no eight-hosted-runner queue-drain pass is claimed yet.

This workflow is a temporary hosted-runner proof, not a permanent controller service. The same controller process and SQLite database can be moved to an always-on Linux host with persistent storage, while GitHub-hosted CPUs remain replaceable remote workers.


### First true eight-GitHub-hosted-runner queue-drain result

Run [#51912324230](https://github.com/pirateal/MatrixFlow/actions/runs/51912324230) completed the controller verification successfully. One controller runner created the SQLite queue, and eight separate GitHub-hosted Ubuntu machines authenticated with different OIDC audiences. All eight reached READY before START.

The controller then verified:

- **64/64** tasks reached `succeeded`.
- **4,194,304 input bytes** were transferred as 64 independent 64 KiB binary task payloads.
- All 64 result frames matched the expected SHA-256 of their corresponding input.
- Every result record included the actual authenticated `completed_by` worker identity.
- All eight workers participated, with task counts: worker-0 **6**, worker-1 **14**, worker-2 **5**, worker-3 **14**, worker-4 **4**, worker-5 **7**, worker-6 **8**, worker-7 **6**.
- Queue state at verification: queued=0, leased=0, succeeded=64, failed=0.

The controller emitted `MFCQ_DISTRIBUTED_RUN=PASS` and posted the DONE marker only after verifying all task results. The overall Actions workflow nevertheless concluded failure because workers 0 and 6 made one more queue poll after the controller had closed its temporary Cloudflare tunnel and received HTTP 530. Their task results were already complete and verified; the failure was in the final worker exit path, not task execution.

Commit [860b31a](https://github.com/pirateal/MatrixFlow/commit/860b31afef05e8a703f475c6442f72f02d2825f0) fixes that race: when a worker receives a transient server error or Cloudflare 530, it checks the GitHub rendezvous for DONE/ABORT and exits cleanly when DONE is already present. The fix is being re-tested in the next run.

This is the first measured proof that **one controller can distribute binary work to eight separate GitHub-hosted CPUs and verify returned results through MatrixFlow**, rather than merely starting eight workers or exchanging peer heartbeats.


## Distributed signed-INT8 MatrixFlow MatVec across eight GitHub CPUs

A second, more computation-specific run passed end-to-end: [#51912369405](https://github.com/pirateal/MatrixFlow/actions/runs/51912369405).

This was not simply a SHA-256 task. Each worker executed a deterministic signed-INT8 matrix-vector product:

- Matrix shape: **128 × 128**, row-major signed INT8.
- Vector shape: **128**, signed INT8.
- Accumulator: signed 64-bit integer.
- Input frame: **16,516 bytes** (4-byte dimensions + 16,384 matrix bytes + 128 vector bytes).
- Result frame: **1,026 bytes** (2-byte row count + 128 × 8-byte accumulators).

The workflow used two phases. First, eight dedicated queues each delivered one task to its corresponding worker, and all eight outputs were checked. Second, a shared `cpu` queue distributed 56 more MatVec tasks across the same eight authenticated workers. The coordinator verified every output against an independent Python-int64 reference.

**Verified totals:** 64/64 tasks succeeded, 0 queued, 0 leased, 0 failed; all 64 result hashes and numeric outputs matched. Every worker completed its dedicated first-wave task and joined the shared queue. Shared-queue task distribution was worker-0=7, worker-1=4, worker-2=7, worker-3=5, worker-4=12, worker-5=8, worker-6=6, worker-7=7. Including the dedicated task, all eight nodes contributed.

This is a stronger demonstration than the earlier hash-only task: the MatrixFlow controller distributed independent numerical workloads to eight separate Linux CPUs, and the result values were checked against a reference implementation. It is still a CPU task-scheduling demonstration, not yet a speedup claim; no single-node baseline comparison was made in this run.


## Hermes 3 8B: first generated output, then full-prompt transport experiment

Run [#51911768682](https://github.com/pirateal/MatrixFlow/actions/runs/51911768682) completed with all eight CPU workers and the distributed client job successful.

The diagnostic evidence is deliberately narrower than a successful assistant/tool response:

- The complete 32-block route across eight workers passed.
- An ordinary remote forward returned a finite `(1, 1, 128256)` logits tensor in 4.2669 seconds.
- A one-token cached prefill followed by two cached decode calls generated two tokens in 9.9799 seconds. The text was `Question:`; it did **not** parse as the expected `get_cluster_status` tool call.
- A 64 KiB raw binary echo returned exactly with matching SHA-256. Raw echoes at 256 KiB, 1 MiB and 4 MiB were reset by the peer.
- The actual Hermes tool prompt is 206 tokens, but this diagnostic run intentionally truncated it to one token. Full-prompt inference remains outstanding.

The next client/server diagnostic uses 16 KiB P2P send chunks with a drain after every chunk. It processes the full 206-token prompt as 3-token micro-prefill segments within one persistent Petals inference session, then attempts two greedy decode steps. The same run repeats the 64 KiB to 4 MiB raw echo size ladder using incremental writes. The goal is to distinguish flow-control pressure from a hard stream cap and to preserve the full prompt without sending a multi-megabyte activation in one remote RPC.

This is not yet an inference success for the full Hermes prompt and it is not a tool-call success. Those require full 206-token prefill, valid generated text/tool-call structure, and result verification.


## Native C INT8 MatVec across eight GitHub CPUs — verified

Run [#51912811102](https://github.com/pirateal/MatrixFlow/actions/runs/51912811102) completed successfully, including controller, all eight independent worker jobs and rendezvous cleanup.

The earlier eight-CPU MatVec run used the Python reference implementation in each worker. This run compiled the repository's native kernel on the controller and on every worker:

- Source: experiments/nat_traversal/int8_matvec.c
- Function: mfrc_int8_matvec
- Compiler flags: -O3 -DNDEBUG -Wall -Wextra -Werror -fPIC -shared
- Binding: ctypes, signed INT8 matrix/vector pointers, signed INT64 output pointer.
- Each worker's known-vector and generated-tile self-tests compared native results byte-for-byte with the Python implementation and emitted MFC_INT8_MATVEC_NATIVE_C=PASS reference=python-int64.
- Each worker then executed its assigned tasks using backend=native-c.
- The controller remained independent: it computed the expected MatVec outputs with Python-int64 and checked every returned value/result digest.

**Final controller checks:** 64/64 successful numerical tasks; first phase assigned and acknowledged one task from each of eight workers; shared queue drained all 56 additional tasks; queued=0, leased=0, failed=0; result integrity PASS. All eight worker jobs and the controller job completed successfully, followed by successful rendezvous cleanup.

Shared-queue task counts were worker-0=4, worker-1=2, worker-2=10, worker-3=11, worker-4=6, worker-5=10, worker-6=2, worker-7=11. Each worker also completed its separate first-wave task. Worker jobs reported approximately 31.3–33.0 seconds of elapsed time for their queue-drain stage, including polling and HTTP result commits; this is not a kernel-only timing measurement.

This demonstrates the same native C MatVec implementation compiling and producing reference-identical results on eight separate GitHub Linux CPUs under one authenticated task queue. It does **not** yet establish a speedup. A fair next benchmark must time the native function and Python function locally on each worker over repeated identical tiles, then separately account for task transport, claim/commit latency and end-to-end throughput.


## Same-runner native C versus Python benchmark

Added experiments/network_controller/benchmark_int8_matvec.py. It warms both implementations, executes alternating sample order, uses five repeated samples, and reports the median time per 128×128 signed-INT8 MatVec. It checks native output against the exact Python reference before timing. The measurement includes Python-side payload parsing, input conversion, ctypes invocation and result packing, so it reflects the actual worker compute functions rather than only the inner C loop.

The distributed INT8 workflow now compiles the native kernel and runs this benchmark on the controller and each of the eight GitHub CPU workers before draining tasks. The benchmark output is diagnostic and must not be confused with end-to-end queue throughput, which also includes HTTP claims, heartbeats, result upload and controller verification.

The current native-C queue validation is run [#51912811102](https://github.com/pirateal/MatrixFlow/actions/runs/51912811102), which passed all ten jobs with 64/64 correct results. The next benchmark-enabled attempt is queued as [#51913320820](https://github.com/pirateal/MatrixFlow/actions/runs/51913320820). The workflow briefly tested a two-worker scheduling cap, but that deadlocked by design because the controller waits for all eight workers to announce READY before releasing the phase-one work. The cap has been restored to eight simultaneous workers.

## Implementation reference

The durable compute queue, OIDC role model, MFC1 task endpoints, lease semantics, configuration and operational caveats are described in [DURABLE_COMPUTE_TASK_API.md](DURABLE_COMPUTE_TASK_API.md).


## Native C kernel performance measurement — 26 December 2026

Benchmark-enabled run [#51913320820](https://github.com/pirateal/MatrixFlow/actions/runs/51913320820) passed all 11 jobs: controller, eight workers, rendezvous bootstrap and cleanup. Each machine compiled the same INT8 C source and ran five paired samples of 50 identical 128×128 MatVec calls for Python and native-C backends, with five warmup calls for each implementation and alternating measurement order. Both implementations produced byte-identical outputs before any timing was accepted.

Across the eight worker CPUs:
- Native C median-of-medians: approximately **19.64 microseconds per MatVec**.
- Python reference median-of-medians: approximately **1.924 milliseconds per MatVec**.
- Median of the eight per-worker speed ratios: **87.92×**.
- Per-worker speed ratio range: **77.49× to 108.98×**.
- Native C measured median range: approximately 16.26–29.17 microseconds.
- Python measured median range: approximately 1.42–2.27 milliseconds.

The benchmark includes the Python/ctypes payload conversion and result packing used by the worker, not only the C inner loop. The exact GitHub runner CPU SKU was not exposed in this run, so the result is a measured same-machine implementation comparison, not a processor-to-processor comparison. Controller-node result was also consistent: 12.83 microseconds native versus 1.360 milliseconds Python, about 106.0×.

The controller then independently verified the distributed execution: 64/64 INT8 MatVec tasks, all eight worker identities participating, every result matching the Python-int64 oracle, and zero queued/leased/failed work. The complete successful run is [#51913320820](https://github.com/pirateal/MatrixFlow/actions/runs/51913320820).

This speedup applies to this pure-Python reference versus the native C implementation for the 128×128 tile workload. It does not imply the distributed queue or an LLM inference pipeline is 88× faster. The worker task logs show roughly 32–34 seconds per worker to drain their allocated shared tasks, dominated by task polling, HTTPS claim/commit operations and controller scheduling rather than the ~20 microsecond MatVec kernel.


## AVX2 runtime dispatch added to native INT8 MatVec

A follow-on optimisation is now committed to experiments/nat_traversal/int8_matvec.c. The original scalar native-C implementation remains available as the portable fallback. The new mfrc_int8_matvec_auto entry point checks CPU features at runtime and selects an AVX2 implementation where supported; non-AVX2 and non-x86 builds use the original scalar path. The vector loop processes 16 signed INT8 matrix/vector values per iteration, widens products into INT64 accumulators, and has a scalar tail for odd/non-vector-width dimensions.

The worker uses the auto-dispatched entry point when available and reports the selected backend as native-c-avx2 or native-c-portable. Its self-test now compares native output against the Python reference on non-aligned column counts as well as the regular 128×128 tile.

GitHub compiled the new C source successfully in the NAT traversal unit-test workflow [#51914109140](https://github.com/pirateal/MatrixFlow/actions/runs/51914109140). The durable eight-CPU queue run and updated worker self-tests are still pending; AVX2 correctness/performance across the fleet is not yet claimed. The earlier 87.92× comparison is scalar native C versus Python, not AVX2.


## Batched INT8 eight-CPU compute experiment

Created a separate branch `matrixflow-int8-batch-experiment` to avoid disturbing the active Hermes workflow. The new batch kernel reuses one 128×128 signed-INT8 matrix across 64 vectors per task:

- Input payload: 24,582 bytes; output: 65,540 bytes.
- 1,048,576 multiply-accumulates per task.
- 8 first-wave tasks guarantee all eight GitHub CPU runners execute.
- 56 follow-on tasks are claimed from a shared CPU queue.
- Expected total: 64 tasks, 4,096 vectors and 67,108,864 multiply-accumulates.

The native C batch entry point reuses the current AVX2/portable runtime-dispatched kernel. Each worker benchmarks native C against a Python INT64 reference before queue participation. The controller validates every output vector and SHA-256 result digest. This measures task batching and network-overhead amortization without claiming that network time is compute time.
