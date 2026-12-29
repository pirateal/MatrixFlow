# MatrixFlow Operations Console — warm-standby ingress failover prototype

Branch: `matrixflow-ops-ingress-runtime-failover-v1`

This branch develops the runtime behaviour needed after multiple public ingress providers have passed external DNS and HTTPS qualification. It is isolated from the active preview branch and from `main`.

## Runtime design

1. Start and qualify the configured providers in priority order: Cloudflare Quick Tunnel, Pinggy HTTP, then localhost.run.
2. Keep every successful provider process alive as a warm standby instead of immediately shutting down the non-selected providers.
3. Periodically probe the selected public URL. Three consecutive HTTPS failures, or tunnel-process exit, mark the active provider failed.
4. Recheck each remaining live standby in priority order. A standby is eligible only if its public DNS and actual Operations Console HTTPS page marker still pass.
5. Promote the first verified standby, publish its URL to the preview pointer, and keep every other verified standby alive.
6. Retire only provider processes that exited or failed re-verification.
7. If no warm standby remains, withdraw the pointer and attempt to reacquire providers. The runner continues retrying while it remains alive.
8. On runner shutdown or cancellation, attempt to withdraw the public preview pointer before terminating tunnel processes.

The pointer contents are written with actual newline characters and updated using the current contents-file SHA. Publish and withdrawal helpers return success/failure so local state does not assume that a GitHub pointer write succeeded.

## Regression evidence

- [GitHub Actions run #52562091847](https://github.com/pirateal/MatrixFlow/actions/runs/52562091847) — **PASS**.
- Python compilation passed.
- Qualifier self-tests passed, including:
  - provider hostname patterns and explicit IPv4 loopback command targets;
  - exception-safe fallback from one provider to the next;
  - provider-order wraparound;
  - choosing a still-running standby;
  - skipping a failed standby;
  - retaining all verified standbys rather than terminating the backups;
  - returning no candidates when every standby is unavailable.
- The local Operations Console HTTP smoke test passed.

Earlier intermediate failures were self-test expectation or fixture errors (provider-order wraparound and a verifier that intentionally rejected one standby while the test expected it to be retained). They were corrected; those runs did not test public providers.

## Scope and remaining qualification

This is a **logic regression test**, not a live test that deliberately waits for a Pinggy free tunnel to expire. The current public preview workflow remains on `matrixflow-ops-ingress-reliability-v1`; this runtime-failover prototype has not been merged there or into `main`.

Before enabling it for live preview hosting, perform a controlled end-to-end test that:
- starts and qualifies at least two provider tunnels;
- demonstrates repeated active-provider keepalive passes;
- injects or waits for active tunnel loss;
- records the failover event and verifies the standby via independent DNS plus external page marker;
- confirms the pointer changes to the replacement URL;
- confirms the remaining healthy standby is still alive;
- cancels the runner and verifies that the pointer is withdrawn.

Temporary free tunnels remain externally operated services. This design improves continuity between available provider sessions; it does not create a reserved hostname or an always-on server.
