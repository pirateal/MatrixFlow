# MatrixFlow Operations Console

A small, read-only web control-room prototype for observing the MatrixFlow
distributed fabric. The visual language is inspired by EtherApe: nodes,
communication edges, animated flow particles, worker inventory, handover
phases, and heartbeat/lease panels.

## Current status

- The dashboard is implemented as a static browser application.
- It starts in **DEMO TELEMETRY** mode. The eight workers and animated traffic
  are illustrative, not claims about currently running machines.
- The optional telemetry bridge reads a locally generated JSON snapshot and
  exports only allowlisted fields.
- No endpoint can execute shell commands, start/stop workers, alter routes, or
  trigger handovers.
- The Linux desktop is deliberately not exposed by this first public dashboard.
  A remote desktop is equivalent to remote shell access and must be protected
  by Cloudflare Access plus its own authentication.
- The GitHub-hosted preview is a temporary external-edge test, not a stable
  service identity and not a MatrixFlow-overlay-routed browser session.

## Public preview acceptance gate

The live-preview workflow must not publish a URL until all three external checks
pass:

1. Cloudflare DNS-over-HTTPS returns an A or AAAA answer for the issued host.
2. Google Public DNS-over-HTTPS independently returns an A or AAAA answer.
3. A public HTTPS GET succeeds and returns the expected MatrixFlow Operations
   Console page marker.

The workflow repeats those checks while the preview is running. A loopback
HTTP check alone is never sufficient. A URL is temporary and expires when its
GitHub-hosted runner stops; do not treat the pointer-branch record as proof that
the runner is still alive. Always inspect the run state and the external checks.

This gate improves validation of temporary ingress. It does not create a stable
hostname. A stable browser address requires an owner-controlled domain and a
managed ingress/service-identity design. MatrixFlow's private router cannot
remove the browser's need for an initial public bootstrap address.

## Run locally

From this directory:

```sh
docker compose up -d dashboard telemetry
```

Open http://127.0.0.1:8080. The dashboard remains in demo mode until a snapshot
is written to `./state/status.json`. Create the directory first. Example:

```sh
mkdir -p state
cat > state/status.json <<'JSON'
{
  "generated_at": "2026-12-30T00:00:00Z",
  "workers": [
    {"id":"worker-a","role":"compute","arch":"x86_64","state":"ACTIVE","cpu":21,"mem":35},
    {"id":"worker-b","role":"standby","arch":"aarch64","state":"STANDBY","cpu":2,"mem":10}
  ],
  "links_count": 1,
  "services_count": 1,
  "handover_state": "IDLE",
  "flows": [
    {"source":"worker-a","destination":"worker-b","channel":"checkpoint","rate_mbps":4.2}
  ]
}
JSON
```

The telemetry bridge listens only on loopback when run directly. In Docker it is
reachable only on the private compose network. The dashboard's nginx proxy
configuration will need an `/api/` reverse-proxy location to the telemetry
service before live data appears; demo mode is intentionally retained if the
API is absent.

## Cloudflare Tunnel

1. Create a named Cloudflare Tunnel in the Cloudflare dashboard.
2. Add a public hostname such as `matrixflow.example.com` routed to
   `http://dashboard:80` using a Cloudflare-managed tunnel configuration, or
   use the cloudflared container after configuring its ingress.
3. Put the hostname behind Cloudflare Access if any operational details are
   sensitive. For a deliberately public page, publish only sanitized read-only
   metrics and no private addresses, secrets, terminal or control API.
4. Store the tunnel token in a local `.env` file; never commit it.
5. Start with `docker compose --profile tunnel up -d`.

The current compose file provides the dashboard and telemetry services; the
Cloudflare Tunnel profile is a deployment scaffold, not a completed Cloudflare
deployment. A hostname, account, tunnel token and DNS route must be configured
by the account owner. No public URL is claimed until it is tested from outside.

## Linux desktop

A browser-based XFCE desktop (for example LinuxServer Webtop) can be added as a
separate service. Do not publish it without Cloudflare Access and a strong
container password. The requested no-credential experience is suitable only
for a sanitized read-only status page, never for a desktop or terminal.

## Telemetry contract

The agent reads `MATRIXFLOW_STATUS_FILE` (default
`/var/lib/matrixflow/status.json`) and serves:

- `GET /healthz`
- `GET /api/v1/status`

The schema is intentionally small and architecture-neutral. A future MatrixFlow
worker adapter should publish worker IDs, logical roles, architecture labels,
coarse CPU/memory percentages, link counts, service counts, handover state and
sanitized flow counters. Do not publish authentication material, raw IP
addresses, environment variables, process arguments, or unredacted logs.

## Next integration milestones

1. Connect worker registration and heartbeat events to the snapshot writer.
2. Feed real byte counters from the authenticated multiplexed transport into
   the EtherApe-inspired flow graph.
3. Add real lease deadlines, handshake phases and handover journal events.
4. Add a protected Linux desktop and operator authentication.
5. Test multi-worker telemetry and service migration before labelling any
   topology as live.

## Windows quick start

With Docker Desktop running, double-click `start-local.bat` to start the local
read-only dashboard at http://127.0.0.1:8080.

If the Cloudflare Tunnel client (`cloudflared`) is installed, double-click
`start-cloudflare-preview.bat` to create a temporary public Quick Tunnel URL.
Keep its window open; closing it ends the public preview. Anyone with that URL
can view the sanitized read-only dashboard. Do not point a public Quick Tunnel
at Webtop or any administrative endpoint.


## Ingress qualification findings — 2026-12-29

The hosted qualification run [#52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180)
passed local component and dashboard-origin checks, but did **not** qualify any
public provider. Its logs established three separate issues:

- Cloudflare Quick Tunnel printed a hostname, but Cloudflare DNS and Google
  Public DNS both returned NXDOMAIN throughout the probe window. Tunnel process
  startup/registration is therefore not treated as public readiness.
- Pinggy announced two hostnames and both DNS resolvers returned records for the
  first candidate. Repeated HTTPS requests returned HTTP 200 with content that
  was not the MatrixFlow dashboard. The prior harness stopped after testing
  only the first hostname, so the second announced hostname was never tried.
- localhost.run printed a real rotating `*.app.lhr.life` tunnel hostname, but
  the parser mistakenly selected the documentation URL
  `https://admin.localhost.run`. That URL returned an unrelated HTTP 200 page.
  The free service also reported substantial request throttling.

The qualification harness has been corrected on
`matrixflow-ops-ingress-reliability-v1` to recognise the actual
`*.app.lhr.life` endpoint and reject the documentation hostname. For SSH-based
providers it now collects all announced tunnel candidates and tests each
candidate's external HTTPS page content before rejecting the provider. This
is a parser/qualification correction, not evidence that any provider now works.
The next hosted run must pass the external page-marker check before any preview
URL is published or selected.

The public preview remains separate from the authenticated MatrixFlow worker
overlay. Do not weaken internal authentication or routing to compensate for
temporary public-ingress provider failures.


### Latest public ingress test findings

The current test harness now distinguishes a tunnel URL from the actual hostname assigned to the runner. Pinggy can announce more than one alias for one remote forward; localhost.run's welcome banner can mention `admin.localhost.run` before it prints the random `*.app.lhr.life` address. The qualifier now checks the assigned hostname(s), not the provider's documentation link.

Pinggy's HTTP-mode test sends its documented `X-Pinggy-No-Screen: 1` header and then checks the actual page marker. Both Cloudflare and Google public DNS must independently return an A or AAAA address before the dashboard URL is accepted. A Pinggy MatrixFlow WSS + pinned-inner-TLS pass is recorded separately from the static dashboard HTTPS test.


## AI service capability inventory — 2026-12-30

The telemetry snapshot contract now has optional, allowlisted `models` and
`audio_services` collections. The read-only bridge exposes them through
`GET /api/v1/capabilities` and includes them in `GET /api/v1/status`.

Example snapshot fields:

```json
{
  "models": [{
    "id": "qwen-runner",
    "worker_id": "worker-arm-01",
    "provider": "openai-compatible",
    "model": "Qwen3",
    "protocol": "chat-completions",
    "quantization": "Q4_K_M",
    "modalities": ["text"],
    "tool_calling": true,
    "context_tokens": 32768,
    "state": "ONLINE"
  }],
  "audio_services": [{
    "id": "whisper-stt",
    "worker_id": "worker-x86-01",
    "kind": "stt",
    "model": "Whisper",
    "languages": ["en"],
    "sample_rate_hz": 16000,
    "state": "ONLINE"
  }]
}
```

Only sanitized metadata is returned. Private endpoint URLs, API keys, local
paths, arbitrary environment data and audio payloads are not part of this
contract. Valid model states are `ONLINE`, `OFFLINE`, `DEGRADED` and
`STARTING`; audio kinds are `stt` and `tts`. This is a capability inventory
contract, not yet automatic model discovery or a remote inference endpoint.
The controller/model router and authenticated command API are separate
milestones in
[`docs/operations/AI_OPERATIONS_CONTROL_PLANE_ROADMAP.md`](../../docs/operations/AI_OPERATIONS_CONTROL_PLANE_ROADMAP.md).

The dashboard's current visible controls remain a read-only prototype; no
worker command, model invocation or audio job can be started from the browser
yet. The next UI change must wire a real control to an authenticated API and
verify its correlated result. Do not expose the telemetry bridge as a control
plane.


## Hardware swarm interface

A second, hardware-oriented operator view is available at
[`swarm.html`](swarm.html). It provides dedicated views for worker hardware,
service placement, Ollama/model services, speech runtimes, internal routes and
diagnostics. The existing Operations Console links to it as **Hardware Swarm**.

The swarm page requests same-origin `GET /api/v1/status` and refreshes every
15 seconds. It starts with an honest disconnected state and does not fabricate
worker inventory, CPU/cache/RAM figures or active placements. The current
telemetry snapshot contract does not yet provide the complete hardware
inventory or reservation registry, so those panels remain empty until the
authenticated controller and worker agents publish them. Placement controls
are intentionally not enabled.

For a local preview, serve this directory with any static HTTP server, for
example:

```sh
python3 -m http.server 8080
```

Then open http://127.0.0.1:8080/swarm.html. This static preview is not a public
deployment and its API calls will remain disconnected unless a same-origin
controller proxy is configured.

A GitHub Pages deployment workflow is included in
`.github/workflows/matrixflow-swarm-ui.yml`. The intended site address is
https://pirateal.github.io/MatrixFlow/ after the repository's Pages deployment
is successfully enabled and the workflow completes. Do not treat that URL as
live until the deployment job publishes its page URL and an external HTTP
check succeeds.
