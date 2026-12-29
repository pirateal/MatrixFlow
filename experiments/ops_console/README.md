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

## Temporary public ingress provider results

Public web ingress and the private MatrixFlow worker overlay are separate layers. The current qualification records are maintained in [the ingress qualification ledger](../../docs/ops_console/INGRESS_QUALIFICATION_LEDGER.md).

| Provider/mode | Command pattern | Verified result |
|---|---|---|
| Cloudflare Quick Tunnel | `cloudflared tunnel --url http://127.0.0.1:8080` | In two qualification runs the tunnel registered with the Cloudflare edge, but the generated `trycloudflare.com` hostname returned NXDOMAIN at Cloudflare DoH and Google DoH. No public dashboard page was reachable in those runs. |
| Pinggy HTTP | `ssh -p 443 -R0:localhost:8080 free.pinggy.io` | MatrixFlow WSS plus pinned inner TLS passed in run #52555257973. The static dashboard HTTPS qualification is recorded separately and must be checked before sharing a website URL. |
| Pinggy TCP | `ssh -p 443 -R0:localhost:8766 tcp@free.pinggy.io` | Existing MatrixFlow raw TCP relay tests passed. This is not the HTTP website mode. |
| localhost.run | `ssh -R 80:localhost:8080 nokey@localhost.run` | Documented free HTTPS reverse-tunnel option; the current multi-provider Actions qualification is the place to check its actual test outcome. |

Pinggy HTTP terminates public HTTPS at Pinggy and forwards the HTTP/WebSocket request through the encrypted SSH tunnel to the local service. Its free tunnel prints more than one hostname format, so the MatrixFlow parser accepts `*.a.pinggy.link`, `*.run.pinggy-free.link`, and `*.free.pinggy.net`. The free public hostname is temporary. Pinggy's free browser flow may show a one-time interstitial; that is not an access-control system.

The MatrixFlow `pinggy` provider remains raw TCP mode. The new `pinggy-http` provider is the separate HTTPS/WSS mode. Do not change one into the other or describe a static website pass as a complete worker-overlay/handover pass.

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
