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
