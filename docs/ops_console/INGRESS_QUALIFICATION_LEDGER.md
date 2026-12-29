# MatrixFlow Operations Console — ingress qualification ledger

Status: qualification work on `matrixflow-ops-ingress-reliability-v1`.
This ledger distinguishes public web ingress from the private MatrixFlow worker fabric.

## Confirmed architecture boundaries

| Component | What it does | What it does not do |
|---|---|---|
| Cloudflare Quick Tunnel (`cloudflared tunnel --url http://127.0.0.1:8080`) | Publishes a temporary HTTPS URL and forwards browser requests to the local dashboard | Does not provide a reserved hostname, durable service identity, or MatrixFlow worker routing |
| MatrixFlow authenticated reverse-link / mux fabric | Carries authenticated worker-to-worker TCP streams through outbound worker links and a controller relay | Does not by itself create public browser DNS or an HTTPS website |
| MatrixFlow ingress watchdog (`experiments/network_node/ingress_watchdog.py`) | Supervises Cloudflare WSS, Pinggy raw TCP, and Pinggy HTTP/WSS ingress for the MatrixFlow `/mfrpc` endpoint; probes public WebSocket reachability and can verify a pinned inner TLS certificate | It is not a static-site host; its readiness probe is specific to `/mfrpc` |
| Pinggy HTTP mode | Provides public HTTPS for an HTTP origin; the real MatrixFlow `/mfrpc` WSS + pinned-inner-TLS path has now passed qualification | It is distinct from Pinggy TCP mode; the dashboard's HTTP pass and the MatrixFlow WSS pass are separate tests |

## Existing verified MatrixFlow transport evidence

- The repository's reverse-link design uses outbound WSS/WS connections from workers to a controller relay; the controller multiplexes permitted streams between authenticated workers.
- The existing `ingress_watchdog.py` supports Cloudflare and Pinggy providers, publishes a new generation only after a public WebSocket upgrade reaches the controller, and optionally verifies the inner pinned TLS certificate.
- The existing `ingress_watchdog_test.py` checks provider parsing, provider command construction, fallback selection, retry behaviour, TLS-pin validation and atomic generation state.
- Earlier documented multi-runner experiments include two- and four-worker reverse-link tests and Cloudflare/Pinggy ingress replacement. These prove private worker transport through a relay, not a browser-facing static web deployment.

## Operations Console qualification protocol

The new qualification workflow is deliberately stricter than the old preview job:

1. Compile and run the existing MatrixFlow ingress watchdog tests.
2. Validate the dashboard assets and local HTTP origin.
3. Start a free Cloudflare Quick Tunnel and obtain its generated hostname.
4. Require an A/AAAA DNS answer from both Cloudflare DoH and Google Public DNS.
5. Require an external HTTPS GET to return the actual Operations Console page marker.
6. Stop the first tunnel, start a replacement, require a different hostname, and repeat DNS plus HTTPS checks.
7. Publish the replacement URL only after every gate passes.
8. Keep the runner alive and repeatedly check the public HTTPS page.

The workflow intentionally does not call the GitHub Deployments API; an earlier implementation obtained a tunnel URL but failed during a deployment/status API operation with HTTP 409. That GitHub API failure was not a Cloudflare DNS failure.

## Evidence classification

- PASS means a named GitHub Actions run completed the corresponding check successfully.
- FAIL means a completed run captured a failing check and its logs.
- CANCELLED means no conclusion about the check; never count it as a DNS failure.
- A Quick Tunnel URL is temporary and expires when its runner/tunnel exits.
- A successful static-site Quick Tunnel test does not mean the browser's HTTP request travelled through the MatrixFlow worker overlay.
- No claim of permanent DNS, always-on hosting, or transparent cross-runner service migration is made here.

## Current qualification run

The workflow on this branch is `.github/workflows/matrixflow-ops-console-ingress-qualification.yml`.
Append the run URL, run ID, first and replacement hostnames, DNS results, HTTPS results, and any failure log diagnosis here after execution. Do not write PASS before the workflow actually passes.


## Superseded execution record — run #52551372741

- Branch: `matrixflow-ops-ingress-reliability-v1`
- Workflow: [MatrixFlow Operations Console — Ingress Qualification](https://github.com/pirateal/MatrixFlow/actions/runs/52551372741)
- Preflight: **PASS** — Python compilation and the existing MatrixFlow ingress-watchdog tests passed; dashboard assets and local HTTP smoke test passed.
- Public ingress stage: **CANCELLED** when the next commit was pushed to tighten network probe timeouts. This run is not evidence of a DNS failure.
- Earlier runs #52551276124 and #52551345214 were cancelled by workflow corrections; they are not DNS failures.
- Do not reuse or publish a hostname until the public-ingress stage passes and the pointer branch has been updated by the workflow.


## Current bounded-timeout execution — run #52551707543

- [GitHub Actions run #52551707543](https://github.com/pirateal/MatrixFlow/actions/runs/52551707543)
- Corrected Cloudflare hostname parser and reduced each DNS/HTTPS request timeout to keep failures diagnosable.
- Preflight: **PASS** — ingress-watchdog tests and local dashboard HTTP test passed.
- Public ingress: **IN PROGRESS** at last check. Cloudflare client installation passed; the external qualification step is still running.
- No URL is published until both DNS providers and the external page-content test pass for the first and replacement tunnel generations.


## Failure diagnosis — run #52551707543

- Preflight: **PASS**.
- Cloudflare client installation: **PASS**.
- Quick Tunnel hostname allocation: **PASS** — Cloudflare emitted `https://brighton-melissa-controlling-validity.trycloudflare.com`.
- External DNS: **FAIL** during the qualification window. Both Cloudflare DoH and Google Public DNS returned no accepted A/AAAA answer on all 30 attempts.
- External HTTPS: **FAIL** — runner-side curl reported `Could not resolve host`.
- Replacement generation: not attempted because the first generation did not pass.
- No URL was published. This is a genuine DNS/readiness failure, unlike the earlier cancelled runs.

### Corrective hypothesis and next test

The workflow was probing immediately after the hostname appeared in cloudflared's output. The older Ollama hosting workflow explicitly waited for the `Registered tunnel connection` log marker before treating the tunnel as established. The qualification workflow now adopts that proven registration gate and prints cloudflared diagnostics if registration times out. This will distinguish "hostname allocated but edge connection not registered" from "registered tunnel but DNS not resolving".


## Registration-gated rerun — run #52552177053

- [GitHub Actions run #52552177053](https://github.com/pirateal/MatrixFlow/actions/runs/52552177053)
- Preflight: **PASS**.
- Cloudflare client installation: **PASS**.
- Public ingress qualification: **IN PROGRESS** at last observation.
- This version waits for cloudflared's `Registered tunnel connection` marker before starting DNS/HTTPS probes. The final outcome and provider diagnostics must be appended after the run completes.


## Confirmed Cloudflare and Pinggy diagnosis — run #52553744039

- [GitHub Actions run #52553744039](https://github.com/pirateal/MatrixFlow/actions/runs/52553744039)
- Preflight: **PASS** — watchdog compilation and unit tests, qualifier self-test, dashboard assets and local HTTP origin passed.
- Cloudflare Quick Tunnel allocated `https://spring-indicator-agricultural-fool.trycloudflare.com`.
- Cloudflare edge registration: **PASS** — `Registered tunnel connection` was present. Cloudflare's own pre-checks also passed DNS for the Argotunnel regions, UDP/QUIC to both regions, TCP/HTTP2 to both regions, and access to `api.cloudflare.com:443`.
- Public hostname DNS: **FAIL** — Cloudflare DoH and Google DoH returned DNS status `3` (NXDOMAIN) for A, AAAA and CNAME. The runner's system resolver also returned `gaierror: Name or service not known`.
- Public HTTPS: **FAIL** — 89 attempts over the verification window all failed at name resolution. No HTTP request reached the local dashboard.
- This is a second confirmed instance of "edge connected, Quick Tunnel hostname not published/resolvable" and is not a failure of the MatrixFlow private worker router.

The same run then started Pinggy HTTP mode successfully: SSH created a reverse-forwarded port and printed both `*.free.pinggy.net` and `*.run.pinggy-free.link` HTTPS hosts. The qualification harness still only recognised the old `*.pinggy.link` suffix, so it waited 120 seconds and failed to parse the output. That was a **test-harness parser failure**, not evidence that Pinggy itself failed. Because the provider exception was not caught by the runner sequence, localhost.run was not attempted in this run.

## Pinggy HTTP to MatrixFlow WSS + pinned TLS — run #52555257973

- [GitHub Actions run #52555257973](https://github.com/pirateal/MatrixFlow/actions/runs/52555257973)
- Branch: `matrixflow-pinggy-http-wss-qualification-v1`.
- Preflight: **PASS** — Python compilation, watchdog unit tests and the local MatrixFlow controller/TLS integration test passed.
- Pinggy default HTTP tunnel: **PASS** — SSH reverse forwarding allocated a remote port and printed both public HTTPS host formats.
- The qualification parser accepted `https://akorv-3-42-157-23.run.pinggy-free.link` and the existing MatrixFlow `probe_endpoint` reached the local `BridgeController`.
- Public WebSocket upgrade: **PASS**.
- MatrixFlow inner pinned TLS handshake: **PASS**, one attempt.
- Deliberately incorrect inner TLS fingerprint: **REJECTED**, as required.
- Final marker: `PINGGY_MATRIXFLOW_HTTP_WSS_QUALIFICATION_PASS`.

**Scope of this pass:** this proves Pinggy HTTP-mode ingress can carry the MatrixFlow controller's WSS endpoint and preserve the separate pinned inner TLS layer. It does not yet prove worker HMAC authentication, multiplexed peer traffic, or a complete cross-runner service handover over this HTTP-mode tunnel. Those remain separate qualification stages.

The initial run [#52554504639](https://github.com/pirateal/MatrixFlow/actions/runs/52554504639) failed only because the watchdog parser expected `*.a.pinggy.link`; Pinggy actually printed `*.run.pinggy-free.link` and `*.free.pinggy.net`. The parser was expanded to accept all three observed/documented Pinggy HTTP hostname suffixes, and the re-run passed.

