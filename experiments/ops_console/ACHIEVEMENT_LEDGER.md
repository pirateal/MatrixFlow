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


## 2026-12-30 — AI service inventory contract and dashboard view

**Status: implemented; hosted tests passed on this branch.**

- Extended the read-only telemetry sanitizer with bounded, allowlisted model metadata: model ID, worker ID, provider/protocol, quantization, modalities, tool-calling capability, context length and service state.
- Added bounded STT/TTS service metadata: service kind, model, worker, languages, sample rate and state.
- Added `GET /api/v1/capabilities`; the existing status endpoint also includes the two capability collections.
- Added an AI Services dashboard page showing model/tool-calling and speech-service inventory. Empty inventory is explicitly labelled as not yet reported; no sample models are fabricated.
- Added tests for metadata allowlisting, secret/endpoint redaction, invalid states, numeric bounds and the HTTP capabilities endpoint.
- Added a dedicated branch workflow. Run [#52561236645](https://github.com/pirateal/MatrixFlow/actions/runs/52561236645) passed the Python compile/unit suite, read-only API contract checks and dashboard asset smoke test.

**Limitations:** this is a sanitized capability inventory, not automatic process discovery, model inference, audio execution or a command API. The browser still cannot launch jobs. The dashboard's previously reported non-working button remains to be identified and fixed; this branch does not claim it is fixed. The next CI revision also adds a JavaScript parser check for the inline dashboard script.


- Follow-up run [#52561273731](https://github.com/pirateal/MatrixFlow/actions/runs/52561273731) passed the six Python tests, API contract checks, dashboard asset check and Node.js syntax validation of the inline dashboard script.
