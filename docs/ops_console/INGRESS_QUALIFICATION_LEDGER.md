# MatrixFlow Operations Console — ingress qualification ledger

Status: qualification work on `matrixflow-ops-ingress-reliability-v1`.
This ledger distinguishes public web ingress from the private MatrixFlow worker fabric.

## Confirmed architecture boundaries

| Component | What it does | What it does not do |
|---|---|---|
| Cloudflare Quick Tunnel (`cloudflared tunnel --url http://127.0.0.1:8080`) | Publishes a temporary HTTPS URL and forwards browser requests to the local dashboard | Does not provide a reserved hostname, durable service identity, or MatrixFlow worker routing |
| MatrixFlow authenticated reverse-link / mux fabric | Carries authenticated worker-to-worker TCP streams through outbound worker links and a controller relay | Does not by itself create public browser DNS or an HTTPS website |
| MatrixFlow ingress watchdog (`experiments/network_node/ingress_watchdog.py`) | Supervises Cloudflare/Pinggy transport for the MatrixFlow `/mfrpc` WebSocket endpoint; probes real WebSocket reachability and can fail over providers | It is not an HTTP static-site watchdog; its readiness probe is specific to `/mfrpc` |
| Pinggy free SSH reverse tunnel | Has been used for TCP relay and MatrixFlow WebSocket transport, with Cloudflare as an alternate provider | Existing evidence does not establish that the current Operations Console can be served as a public HTTPS site through the same Pinggy mode |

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
- Preflight: **PASS** — existing MatrixFlow ingress-watchdog tests and local dashboard HTTP checks passed.
- Cloudflare client installation: **PASS**.
- Quick Tunnel allocation: **PASS** — Cloudflare emitted `https://discounts-prot-democrat-nominations.trycloudflare.com`.
- Edge registration: **PASS** — cloudflared printed `Registered tunnel connection` before public DNS checks began.
- External DNS: **FAIL** — all 30 checks over approximately 60 seconds returned no accepted A/AAAA answer from Cloudflare DoH or Google DoH.
- External HTTPS: **FAIL** — every request failed with `curl: (6) Could not resolve host`.
- Replacement generation: **NOT TESTED** — first generation did not pass its public HTTPS gate.
- Interpretation: the earlier hypothesis that checks began before edge registration is disproven for this run. Edge registration and DNS publication are separate states. The run proves the hostname was allocated and the tunnel connected to Cloudflare, but public name resolution did not become available during the bounded test.
- No URL was published. This was a genuine public-ingress failure, not a cancelled run.

## Confirmed Pinggy private-transport result — run #52541205539

- [GitHub Actions run #52541205539](https://github.com/pirateal/MatrixFlow/actions/runs/52541205539)
- Four-worker MatrixFlow overlay jobs completed successfully.
- Controller logs repeatedly reported `INGRESS_PERIODIC_HEALTH_PASS` with provider `pinggy`, generation 1, and status `websocket_and_pinned_tls_pass`.
- This proves Pinggy's TCP/SSH reverse-link path can carry the MatrixFlow authenticated WebSocket transport and inner pinned TLS in the tested overlay.
- It does **not** prove that Pinggy serves the Operations Console as a browser-facing public HTTPS website. The existing MatrixFlow command uses `tcp@free.pinggy.io`, which is the raw TCP mode.

## Provider-mode distinction and current qualification — run #52553744039

- [GitHub Actions run #52553744039](https://github.com/pirateal/MatrixFlow/actions/runs/52553744039)
- Preflight: **PASS** — Python compilation, existing MatrixFlow ingress-watchdog tests, new public-provider command/parser self-tests, and the local dashboard HTTP check passed.
- The new qualification harness tests providers against the same end-to-end acceptance condition: a public HTTPS GET must return HTTP 200 containing the Operations Console page marker.
- Cloudflare qualification includes waiting for edge registration, DNS diagnostics for A/AAAA/CNAME through two DoH resolvers, external HTTPS checks, and a second tunnel generation with a different hostname if generation one passes.
- Pinggy is tested in HTTP mode with `ssh -T -p 443 -R0:localhost:8080 free.pinggy.io`; this is deliberately different from MatrixFlow's raw TCP mode (`tcp@free.pinggy.io`).
- localhost.run is a further free SSH HTTP/HTTPS reverse-tunnel candidate: `ssh -T -R 80:localhost:8080 nokey@localhost.run`.
- Public-ingress qualification was **IN PROGRESS** at the time this ledger entry was written. Do not treat the run as passed until the external HTTPS page marker is verified and the preview pointer branch is updated.
- A provider's announced URL, SSH connection, tunnel registration, or successful MatrixFlow `/mfrpc` WebSocket is not enough to pass the website test.
- The new test harness and workflow are on this branch only; no changes were made to `main`.

### Provider documentation references

- Cloudflare Quick Tunnels: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
- Pinggy HTTP tunnels: https://pinggy.io/docs/http_tunnels/
- Pinggy TCP tunnels: https://pinggy.io/docs/tcp_tunnels/
- localhost.run: https://localhost.run/docs/


## Confirmed Cloudflare Quick Tunnel DNS failure — run #52553744039

- [GitHub Actions run #52553744039](https://github.com/pirateal/MatrixFlow/actions/runs/52553744039)
- Preflight: **PASS** — watchdog compilation/unit tests, qualification self-test, dashboard assets and loopback HTTP test passed.
- Quick Tunnel allocation: **PASS** — `https://spring-indicator-agricultural-fool.trycloudflare.com`.
- Cloudflare edge registration: **PASS** — `Registered tunnel connection` was logged.
- Cloudflare's own pre-checks: **PASS** — Argotunnel-region DNS, QUIC/UDP, HTTP/2/TCP, and `api.cloudflare.com:443` connectivity all passed.
- Public DNS: **FAIL** — Cloudflare DoH and Google DoH returned status `3` (NXDOMAIN) for A, AAAA and CNAME. The runner's system resolver also returned `gaierror: Name or service not known`.
- External HTTPS: **FAIL** — 89 requests could not resolve the generated hostname; no request reached the dashboard.
- Conclusion: edge registration and hostname DNS publication are distinct. The failed layer was public resolution of the generated Quick Tunnel hostname, not the runner's connectivity to Cloudflare and not the MatrixFlow private router.

## Pinggy mode parsing correction and MatrixFlow WSS qualification

- First live Pinggy parser attempt: [run #52554504639](https://github.com/pirateal/MatrixFlow/actions/runs/52554504639) — Pinggy SSH connected, allocated a remote forwarding port and printed HTTPS addresses under both `*.run.pinggy-free.link` and `*.free.pinggy.net`; the MatrixFlow parser only accepted `*.a.pinggy.link`, so it timed out without probing either URL. This was a local parser failure, not a Pinggy network failure.
- Corrected live test: [run #52555257973](https://github.com/pirateal/MatrixFlow/actions/runs/52555257973) — **PASS**.
- The corrected parser recognises `*.a.pinggy.link`, `*.run.pinggy-free.link`, and `*.free.pinggy.net`.
- The Pinggy HTTP reverse tunnel carried a public WSS connection to the local MatrixFlow `BridgeController`. The existing watchdog probe completed the WebSocket upgrade and the separate pinned inner-TLS handshake in one attempt.
- A deliberately incorrect inner TLS fingerprint was rejected.
- Scope: proves Pinggy HTTP-mode WSS plus pinned inner TLS to the controller. Does not yet prove worker HMAC authentication, mux peer traffic, or cross-runner service handover over Pinggy HTTP mode. Existing Pinggy TCP worker/overlay tests remain a separate proof.

## Current static-dashboard multi-provider run

- [GitHub Actions run #52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180)
- Preflight: **PASS**.
- Public dashboard qualification: **IN PROGRESS** at the latest observation.
- The run follows Cloudflare Quick Tunnel with Pinggy HTTP aliases and localhost.run. It must still return HTTP 200 with the actual Operations Console page marker before a URL may be published.
- No dashboard URL is verified by the results recorded above; the successful WSS test is not a static website test.


## Static dashboard provider run — #52555072180

- [GitHub Actions run #52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180)
- Preflight: **PASS** — dashboard assets/local HTTP and ingress qualifier self-tests passed.
- Cloudflare: **FAIL** — same registered-edge but public hostname NXDOMAIN result, as described under run #52553744039.
- Pinggy HTTP: SSH allocated the tunnel and DNS resolved through Cloudflare and Google DoH. The single chosen hostname returned HTTP 200 but not the dashboard page marker. The run did not try the second alias. This is an external HTTP wrong-page result; it is not a DNS failure and does not invalidate the separate MatrixFlow WSS/pinned-TLS pass.
- localhost.run: SSH connected and DNS resolved. The parser mistakenly selected the welcome-banner URL `https://admin.localhost.run`. The actual allocated free endpoint appeared later as `https://46825b5628a808.app.lhr.life`. The probe therefore checked the wrong host and received a different HTTP 200 page. The free service also reported throttling. This does not establish that the actual allocated endpoint failed.
- No dashboard URL was published.

### Corrected public-site test

The next qualification now:
- matches localhost.run's actual rotating `*.app.lhr.life` hostname, not its informational admin URL;
- collects every Pinggy hostname announced for one SSH tunnel and tries each alias;
- sends Pinggy's documented `X-Pinggy-No-Screen: 1` header for the public HTTP probe;
- requires A/AAAA answers independently from Cloudflare DoH and Google DoH before accepting HTTPS;
- captures content type, final URL and a bounded response-body sample for a wrong-page diagnosis;
- applies the same provider-aware HTTPS probe to keepalive checks.

Pinggy documents that its free browser screening can be bypassed by the `X-Pinggy-No-Screen` request header: [Pinggy screening documentation](https://pinggy.io/docs/http_tunnels/screening/). localhost.run documents SSH-based HTTPS forwarding and rotating free domains: [localhost.run basics](https://localhost.run/docs).


## Intermediate qualifier self-test corrections

- Runs [#52558622929](https://github.com/pirateal/MatrixFlow/actions/runs/52558622929) and [#52558673822](https://github.com/pirateal/MatrixFlow/actions/runs/52558673822) failed in **preflight only**. The new self-test expected localhost.run's observed `*.app.lhr.life` hostname, while the matcher still accepted only `*.localhost.run`. Public ingress was skipped in both runs, so they provide no evidence for or against the provider.
- Corrected matcher: accept the allocated `*.app.lhr.life` endpoint and reject the informational `admin.localhost.run` link.
- Corrected preflight: **PASS** in [run #52559052851](https://github.com/pirateal/MatrixFlow/actions/runs/52559052851). This confirms the static qualifier self-tests, MatrixFlow watchdog tests and local dashboard smoke test all pass at commit `802323e0b19ca17f5be1d02467e5301ed231a2bd`.
- Public ingress in run #52559052851 is still in progress at the latest observation; no URL is verified until its DNS and HTTPS gates pass.


## First verified public Operations Console URL — run #52559052851

- [GitHub Actions run #52559052851](https://github.com/pirateal/MatrixFlow/actions/runs/52559052851)
- Branch commit under test: `802323e0b19ca17f5be1d02467e5301ed231a2bd`.
- Preflight: **PASS** — MatrixFlow ingress watchdog unit tests, qualifier self-tests and local dashboard HTTP test passed.
- Selected provider: **Pinggy HTTP mode**.
- Published URL: [https://uvnrh-52-250-49-184.free.pinggy.net](https://uvnrh-52-250-49-184.free.pinggy.net).
- Publication gate: **PASS** — the runner's independent Cloudflare DNS-over-HTTPS and Google Public DNS-over-HTTPS lookups returned usable A/AAAA answers; the external HTTPS GET returned HTTP 200 and the exact Operations Console page marker.
- Preview pointer: [OPS_CONSOLE_PREVIEW.md](https://github.com/pirateal/MatrixFlow/blob/matrixflow-ops-console-preview-pointer/OPS_CONSOLE_PREVIEW.md) was updated by the qualification process after the checks passed.
- Keepalive: run remains **IN PROGRESS** and retains the tunnel/runner while periodically rechecking the page. The URL is temporary and expires when this run stops.
- Scope: static read-only Operations Console only. Browser requests are forwarded by Pinggy SSH HTTP ingress; they are not routed through the MatrixFlow worker overlay. The separate Pinggy WSS + pinned-inner-TLS controller pass remains recorded under run #52555257973.

The ChatGPT-side browsing/container resolver could not independently resolve this generated hostname in its isolated network at the time of this record. This does not change the GitHub runner's positive independent-DoH and external-HTTPS test results; do not claim a second independent client-side verification beyond those logged workflow checks.


## Static dashboard qualification — providers passed, runner later cancelled

- [GitHub Actions run #52559052851](https://github.com/pirateal/MatrixFlow/actions/runs/52559052851)
- Preflight: **PASS**.
- Cloudflare Quick Tunnel: **FAIL** — generated host `despite-barrier-diy-functional.trycloudflare.com` returned DNS status 3 (NXDOMAIN) through both Cloudflare and Google DoH in 60 attempts. The system resolver also could not resolve it.
- Pinggy HTTP: **PASS** — both generated aliases were captured. The selected `uvnrh-52-250-49-184.free.pinggy.net` returned A and AAAA addresses through both independent DoH providers; the runner system resolver also resolved it; external HTTPS returned HTTP 200 with the Operations Console marker. The `X-Pinggy-No-Screen: 1` header was sent. Multiple `KEEPALIVE_HTTPS_PASS` checks succeeded.
- localhost.run: **PASS** — the actual assigned `3333f07e8ee8d4.app.lhr.life` host was parsed (not the `admin.localhost.run` documentation link); Cloudflare and Google DoH returned A records; the system resolver resolved it; external HTTPS returned HTTP 200 with the dashboard marker.
- Selected provider: Pinggy, according to the configured priority order (Cloudflare, Pinggy, localhost.run).
- The workflow wrote a verified pointer and served the selected URL for several successful keepalive checks.
- Final run conclusion: **CANCELLED** at 16:08:02 UTC on 2026-12-29. The runner cleanup stopped the tunnel processes; both generated URLs are now withdrawn and must not be reused.
- The logs show the cancellation, but do not identify a reliable cause. No claim is made that Cloudflare or Pinggy terminated the workflow.

This is the first run where both Pinggy and localhost.run independently passed the actual static-dashboard HTTPS acceptance gate. A subsequent active run is still required to hand over a live address.

## Separate fallback hardening regression branch

- Branch: `matrixflow-ops-ingress-hardening-v1`.
- Run: [#52560084495](https://github.com/pirateal/MatrixFlow/actions/runs/52560084495).
- Result: **PASS** — Python compilation, MatrixFlow watchdog tests, qualifier self-tests, exception-safe provider fallback simulation, explicit IPv4 loopback forwarding command checks, and local dashboard HTTP smoke test.
- Changes are isolated on the hardening branch and have not been merged to the qualification branch or `main`.


## Current verified temporary preview — run #52560471921

- [GitHub Actions run #52560471921](https://github.com/pirateal/MatrixFlow/actions/runs/52560471921)
- Preflight: **PASS** — watchdog compilation/unit tests and dashboard local HTTP smoke test passed.
- Static public ingress: **PASS and published** — the preview pointer was updated to [https://eoyok-172-169-238-36.run.pinggy-free.link](https://eoyok-172-169-238-36.run.pinggy-free.link) after the workflow's Cloudflare DoH + Google DoH DNS gate and external HTTPS page-marker gate passed.
- Selected provider: Pinggy HTTP mode.
- Latest observed run status: **IN PROGRESS**; the public-ingress job retains the runner and performs periodic HTTPS keepalive checks. The pointer was checked and still refers to this run.
- Lifetime: Pinggy's free SSH tunnel announced a 60-minute expiry. The link is temporary and will also stop when the GitHub-hosted runner exits. Do not treat it as a permanent domain.
- Scope: static read-only dashboard; browser requests use Pinggy HTTP ingress, not the MatrixFlow worker overlay.
- Independent client limitation: the isolated ChatGPT browser resolver could not fetch this generated host. The positive verification evidence is the GitHub runner's two DoH resolver checks and external HTTPS page-content check. No claim is made of a second independent client-side browser check.

## Warm-standby ingress failover prototype

- Branch: `matrixflow-ops-ingress-runtime-failover-v1`.
- Latest regression run: [#52562091847](https://github.com/pirateal/MatrixFlow/actions/runs/52562091847) — **PASS**.
- Tested: Python compilation, provider hostname and command checks, simulated exception-safe provider fallback, provider-order wraparound, selection of multiple healthy warm standbys, rejection when all standbys fail, and local dashboard HTTP smoke test.
- The prototype keeps all providers that pass initial qualification running as warm standbys. After three consecutive active-provider keepalive failures, it rechecks remaining provider endpoints; it promotes the first verified standby in configured priority order, keeps all other verified standbys alive, updates the preview pointer, and retires only failed alternates.
- On runner shutdown/cancellation, the prototype attempts to withdraw the temporary preview pointer before stopping tunnel processes.
- This run is an **offline regression test** of selection/fallback logic and local HTTP, not a live 60-minute tunnel-expiry test. The runtime-failover branch has not been merged into the active public qualification branch or `main`.
