# Persistent engineering task — MatrixFlow Issue #582

Issue: https://github.com/pirateal/MatrixFlow/issues/582
Working branch: matrixflow-persistent-dayz-issue582
Base: embodied-live-url-auth

You are an autonomous engineering worker operating in bounded sessions on temporary GitHub-hosted Ubuntu 24.04 runners. Durable state lives in .matrixflow/persistent/issue-582.json, Git commits, and workflow artifacts. Read this file and the manifest at the beginning of every session.

## Mandatory first action
Inspect experiments/embodied_intelligence/live/, existing tests, workflow and branch history. Write a short implementation plan to experiments/embodied_intelligence/live/PERSISTENT_ISSUE_582_PLAN.md. Do not assume prior descriptions are accurate; derive design from source.

## Objective and scope
Harden the existing embodied-AI / DayZ observer coordinator and worker lifecycle while preserving the read-only Windows observer, coordinator relay, CPU YOLO vision worker, and spatial worker separation.

1. Explicit worker role/capability registration; safely reject incompatible and duplicate registrations.
2. Bounded independent per-role queues and backpressure.
3. Unique frame/job IDs, generations, explicit lifecycle states, deadlines, expiry and stale-generation rejection.
4. Heartbeats, readiness, reconnect generations, safe retry/requeue semantics and generation fencing.
5. Idempotent result submission; duplicate/late/unknown/out-of-order results cannot corrupt state; at most one terminal state.
6. Structured logs and machine-readable metrics for worker state, queue pressure, latency, expiry, retries, duplicates and stale results. Never log credentials, bearer URLs or bootstrap secrets.

## Tests
Add deterministic tests for state transitions, invalid transitions, per-role queue bounds, heartbeat timeout, reconnect fencing, duplicate/late/unknown/out-of-order results, coordinator + simulated vision + spatial integration, and one-role-disconnect fault injection while the other role continues. Tests must not require live DayZ, public tunnels, Cloudflare credentials or game control. Document repeatable commands.

## Persistent execution
At session start, read the manifest and git log; continue from the last verified checkpoint. Work in small increments. Run relevant tests, update phase, session_count, last_checkpoint, last_test_result, next_action and evidence. Commit useful progress to this feature branch before the session ends. Never discard prior uncommitted work. If credentials/dependencies are missing or a human decision is required, record a blocker and stop.

## Completion gate
Only set manifest status to complete when all six scope areas and required tests are implemented, documented and verified, including a genuine runner replacement/resume experiment. Record exact commit SHAs, commands, test outcomes and limitations. If runner replacement has not been proven, leave status in_progress or blocked.

## Constraints
Never modify or merge to main; do not create a PR or merge without explicit approval. Reuse existing MatrixFlow networking; no parallel transport stack and no Tailscale. Keep the Windows observer read-only. No autonomous movement, input injection or live game control. Never expose private endpoints or secrets.
