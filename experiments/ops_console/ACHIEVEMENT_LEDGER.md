# Operations Console Achievement Ledger

This ledger records verified implementation results separately from design targets and operator observations.

## 2026-12-30 — dashboard opened and used by operator

**Status: user-confirmed milestone.**

The operator reported successfully opening and using the MatrixFlow Operations Console through the externally reachable dashboard route. This is the first operator-confirmed real-use milestone for the dashboard, beyond local-origin checks and tunnel process startup.

**Important qualification:** this record is based on the operator's direct observation and use. It does not assert that the temporary URL is permanent, that every dashboard control works, or that the displayed demo topology represents live workers.

**Known defect reported at the same time:** a dashboard button did not work. The current UI is explicitly read-only: its navigation buttons only change pages, its Linux workspace page is a placeholder, and the telemetry bridge exposes GET-only status/health routes. The exact button/action must be identified and covered by a browser/API regression test before it is labelled operational.

## Existing implementation facts at the start of this branch

- Static Operations Console exists at `experiments/ops_console/index.html`.
- Telemetry bridge `telemetry_agent.py` reads a bounded JSON snapshot and exposes `GET /healthz` and `GET /api/v1/status`.
- Telemetry sanitization tests exist in `test_telemetry_agent.py`.
- Public ingress qualification run #52559052851 had a passing local preflight, but the public-ingress job was cancelled. It is not counted as a successful external provider qualification.
- The external route the operator used is therefore recorded as a real operator experience, not as evidence of a stable deployment or a successful automated provider qualification.

## Next evidence to append

- Exact dashboard control fixed, with browser test and API result.
- Live worker registry populated from authenticated MatrixFlow transport.
- Authenticated command dispatch and audit test.
- Multi-machine model/tool-calling result with model and hardware metadata.
- MoE comparison with measured baseline.
- STT/TTS end-to-end test with audio format and latency.
- OpenCode isolated-runner task with permission and audit evidence.

Never replace a failed or cancelled run with a success claim. Keep the workflow URL, branch, commit, artifact and measured result for each new achievement.
