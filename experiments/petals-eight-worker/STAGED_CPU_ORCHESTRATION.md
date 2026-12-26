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
