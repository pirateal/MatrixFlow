# Swarm Deck boot and worker-session recovery — 2027-01-01

## Incident diagnosis

The dashboard application itself started successfully in the earlier deployment. Its controller report contained `MATRIXFLOW_SWARM_DASHBOARD_READY` and a local `GET /api/v1/health` returned HTTP 200.

The actual long-running pool failure was in the shared `BridgeController.handle_client` lifecycle. After all worker sessions authenticated, each handler used `self.done.wait(180)`. That imposed a hard three-minute lifetime on every worker WebSocket/MuxTunnel session, even when the controller and Swarm Deck were configured for a one-hour run. The worker logs showed successful registration and FP4 task results, followed by `MUX_READ_ERROR ConnectionError peer closed` at the same three-minute boundary.

## Fix

- Added `BridgeController.wait_for_session_end()`, which waits for the explicit controller shutdown event without a fixed 180-second timeout.
- The existing `BridgeController.close()` sets that event and performs graceful MuxTunnel shutdown, so normal teardown remains bounded and deliberate.
- Added a regression test asserting the session wait has no timeout argument.
- Added the reverse-bridge resilience test to the Swarm Deck preflight workflow.
- Changed deployment concurrency to avoid cancelling an active pool on every dashboard commit.
- Increased public tunnel readiness retries and silenced expected transient DNS/connect failures during tunnel warm-up.

## Verification

- Preflight passed on hotfix commit `ecdfb0de461de27471b894d3dbc001649d91bda4`, including hardware-pool tests, dashboard JavaScript validation, and the reverse-bridge resilience suite.
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/53076923607
- Branch: `matrixflow-public-pool-rotation-hotfix-v1`
- Public dashboard: https://attraction-perfect-zus-fibre.trycloudflare.com
- GitHub Actions published the dashboard only after verifying the public homepage HTML and `/api/v1/health`.
- All eight worker jobs (four Ubuntu x86-64 and four Ubuntu ARM64) remained active beyond the former 180-second cutoff. The controller also remained healthy beyond its 300-second worker-acquisition deadline; its startup code only continues after all eight workers register into four active and four standby slots.

## Remaining qualification

The live preview is ephemeral and ends with its GitHub Actions controller run. Continue monitoring task completion, worker heartbeats, and controller teardown. This qualification does not claim recovery from an arbitrary Cloudflare transport outage; reconnecting a worker after a genuinely lost established session remains a separate resilience improvement.


## Operator observation and six-hour soak preparation — 2027-01-01

The operator opened the public Swarm Deck page and reported that it was up, running, and appearing to work well. Record this as a positive operator-observed dashboard milestone. It is not yet a completed endurance qualification.

### Important qualification discovered during review

The live preview run `53076923607` was launched from commit `ecdfb0d`. At that point, the workflow's controller and worker jobs explicitly checked out `matrixflow-public-pool-rotation-v1`, rather than the hotfix branch that contained the session-lifetime change. The active preview was also configured with `--duration 3600` and a 70-minute controller timeout. Therefore the live page must not be represented as proof that the new persistent-session code is active or that a six-hour run has completed.

### Six-hour soak profile prepared

Commit `1657029ddf3e314dd20986f35d18aaa2ef1945d1` updates the workflow on `matrixflow-public-pool-rotation-hotfix-v1`:

- Controller and all eight workers now check out the branch that triggered the workflow (`github.ref_name`), ensuring the tested source and workflow are from the same branch.
- Application duration is set to 21,000 seconds (5 hours 50 minutes), leaving time for startup and orderly teardown within GitHub-hosted runner's six-hour maximum job timeout.
- Controller and worker job timeouts are set to 360 minutes.
- The existing preflight includes the reverse-bridge session-lifetime regression test.
- Deployment concurrency remains non-cancelling, so a new push will not terminate the active preview. The updated soak deployment will therefore queue behind the already-running session rather than replace it.

### Soak acceptance checklist

For the next six-hour deployment, record evidence at startup, after the former 180-second cutoff, at hourly intervals, and at shutdown:

1. Public dashboard homepage and `/api/v1/health` remain reachable.
2. All eight worker identities stay registered: four x86-64 and four ARM64.
3. Four active and four standby roles remain assigned; no unexpected role churn.
4. Worker heartbeats, task counts, and controller events continue advancing.
5. No recurring `peer closed`, unexpected reconnect loops, worker disappearance, or unhandled exceptions.
6. A representative pool task completes with verified output/checksum.
7. Controller and workers exit cleanly at the end of the soak, and the report artifact is preserved.

The six-hour soak is prepared but not yet started or passed. The current live URL belongs to the earlier, one-hour preview and will expire when its controller runner exits.
