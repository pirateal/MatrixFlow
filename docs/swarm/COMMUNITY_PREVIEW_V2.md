# Swarm Deck Community Preview v2

Date: 2027-01-01  
Branch: `matrixflow-swarm-deck-community-v2`  
Base: `matrixflow-public-pool-rotation-hotfix-v1`

## Purpose

Evolve the working mobile Swarm Deck into a welcoming MatrixFlow operations and exploration hub while retaining the existing read-only public dashboard and authenticated worker relay. This is an additive feature branch; `main` is not modified and no merge is authorised.

## New dashboard experiences

- **Universe:** a browser-native Canvas constellation with orbit animation, pointer drag rotation, wheel zoom, pause/resume, reset, and labels. Worker count, identity, architecture, role, and status are populated from the existing controller snapshot. Node positions are intentionally illustrative and are not presented as measured network topology.
- **3D FP4 lattice:** a second interactive 4×4×4, 64-cell cube with four-bit values, pointer rotation, node inspection, deterministic reset, and local value shuffle. This is a visual logic demonstration, not a distributed worker task.
- **Hangout:** a local lounge UI with safe text-only message insertion and a controller-event bulletin. The current server has no shared room/message API, so messages are explicitly local to the visitor's browser tab; they are not broadcast or persisted.
- **Mission Control:** guided links to the Servers, AI Lab, Tools, and Universe pages, plus a compact live fleet/task summary.
- **AI Lab model discovery:** optional `GET /models` discovery against the visitor-configured OpenAI-compatible endpoint. The model URL and API key remain in the browser tab and requests go directly to that endpoint. Discovery is best-effort; CORS and provider API compatibility apply. Manual model IDs remain supported.

## Security and architecture boundaries

- No public worker RPC, shell, SSH, relay, or model-serving port is added.
- The dashboard continues to use the existing sanitized `/api/v1/status` endpoint.
- Worker communications continue through the existing authenticated MatrixFlow MuxTunnel and pinned inner TLS.
- No model API key is sent to the MatrixFlow controller; it is held in session storage for the current tab and sent directly to the configured model endpoint.
- The Hangout is a client-side demo only. A real multi-user chat requires an authenticated, rate-limited server-side room service and a moderation/retention policy; this preview does not pretend to provide that.
- The 3D view is an illustrative projection, not a topology/latency visualisation.

## Preview test profile

The workflow `.github/workflows/matrixflow-mobile-swarm-console.yml` runs a **30-minute feature preview** on this branch, with a 45-minute job timeout, eight Ubuntu workers (four x86-64 and four ARM64), four active and four standby slots, the existing hardware-pool and reverse-bridge regression tests, Python compilation, and JavaScript syntax validation. It checks the public homepage and health endpoint before publishing the temporary dashboard URL to issue #526.

This is a shorter feature-validation run, not the previously prepared six-hour endurance soak. A successful boot and initial health check do not prove the full 30-minute run or a six-hour soak has passed.

## Acceptance checklist

- [ ] Workflow preflight passes, including Python compilation and unit tests.
- [ ] Dashboard JavaScript passes `node --check`.
- [ ] Public homepage and `/api/v1/health` pass before URL publication.
- [ ] Eight workers register with four active and four standby.
- [ ] Overview, Servers, Network, Tools, Arcade, Universe, Hangout, and Mission Control render on desktop and mobile.
- [ ] Universe controls work and worker labels update from live status snapshots.
- [ ] Model discovery reports provider/CORS errors clearly and manual model entry still works.
- [ ] Hangout labels messages as local-only; no shared-chat claim.
- [ ] Controller task counters and events advance during the preview.
- [ ] Controller and workers shut down cleanly and logs/artifacts are preserved.

## Next engineering steps

1. Qualify the new dashboard in the 30-minute run.
2. Add a proper authenticated shared-room service only after defining identity, rate limiting, moderation, and retention.
3. Extend worker service registration so installed Ollama/llama.cpp endpoints can be advertised safely through controller metadata, without exposing raw worker ports.
4. Add an authenticated model gateway or short-lived scoped proxy if browser-to-worker model access is required; do not expose worker model ports publicly.
5. Add a genuine WebGL/Three.js scene only if the dependency and offline asset strategy are justified; current Canvas scene is deliberately dependency-free.
6. After feature validation, run the separate six-hour endurance soak on the corrected session-lifetime code.

## Community preview v3 additions

The dashboard now adds two pages:

- **Code Lab:** a fixed command interpreter (`help`, `status`, `nodes`, `events`, `about`, `fp4 add`, and `logic xor`) that reads only the sanitized controller snapshot. A JavaScript scratchpad runs in a disposable sandboxed iframe with a restrictive Content Security Policy, no same-origin privilege, and no network connections. The frame is terminated after a short execution budget. It is not a remote shell and cannot dispatch commands to workers.
- **Project Guide:** plain-language explanations of worker admission, controller task leases, the authenticated transport, active/standby failover, FP4 logic, cache-local execution, model endpoint boundaries, and the current limits of community chat.

The existing Hangout remains clearly labelled local-only. Public multi-user chat is not enabled: it needs authenticated identity, rate limiting, moderation/reporting, and retention controls before accepting messages.

## Stable Cloudflare hostname configuration

The workflow now supports a Cloudflare named tunnel when all three GitHub settings are configured:

- Repository secret `CLOUDFLARE_TUNNEL_TOKEN`: token for a named tunnel.
- Repository variable `SWARM_DASHBOARD_URL`: public HTTPS dashboard hostname, for example `https://swarm.example.com`.
- Repository variable `SWARM_RELAY_URL`: public HTTPS relay hostname, for example `https://relay.example.com`.

Configure the two public-hostname routes on that named tunnel to forward the dashboard hostname to `http://localhost:8080` and the relay hostname to `http://localhost:8765`. The controller converts the relay URL to WSS for worker transport. The workflow verifies the public dashboard homepage and health endpoint before publishing the URL.

If these settings are absent, the workflow falls back to Cloudflare Quick Tunnels. Those generated `trycloudflare.com` addresses are temporary and expire when the runner or tunnel stops. The current live preview therefore remains temporary until the named tunnel settings are supplied.

## Handshake and acquisition resilience update

The reverse-link controller now welcomes and starts the MuxTunnel for each worker immediately after that worker independently passes the existing run/job identity checks and pinned TLS handshake. The controller's pool-ready gate still requires all eight authenticated links, but a delayed worker no longer prevents the other seven from registering and reporting progress. If a worker disconnects before full pool formation, its pending identity and mux slot are released so that the same authorized worker can reconnect safely. Worker jobs retry transient DNS, tunnel-ingress, and socket failures while emitting bounded diagnostic events. The preview acquisition timeout is now 180 seconds and public dashboard verification is bounded to approximately two minutes after tunnel startup.
