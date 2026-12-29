# MatrixFlow Network Scenario Matrix

**Reviewed:** 2026-12-30  
**Branch:** matrixflow-internal-network-secure-v1  
**Purpose:** Record which network paths have actually worked, where they fail, and what must be tested before the web dashboard is connected to the worker fabric.

This matrix separates four things that are easy to conflate: (1) a tunnel process has started; (2) a public hostname or TCP endpoint has been allocated; (3) the endpoint reaches the correct local origin and completes the required handshake; and (4) an authenticated MatrixFlow worker or browser request completes a routed application operation. Only the last steps prove the service is actually reachable.

## 1. Executive decision

**Keep the controller-routed TLS 1.3 + MuxTunnel + IPv4 TUN overlay as the default internal network.** It is the most comprehensively qualified path and has passed four-runner routing and recovery tests.

- Use outbound worker-to-controller connections. Do not assume a hosted runner can accept an unsolicited inbound connection.
- Keep Cloudflare Quick Tunnel as an ephemeral WebSocket ingress option for the tested MatrixFlow worker protocol, not as the MatrixFlow router or identity authority.
- Pinggy raw TCP is a demonstrated alternative ingress for the worker overlay, but it is ephemeral and its HTTPS browser endpoint was not qualified by the separate web-ingress test.
- Direct UDP/QUIC is a promising two-host optimization experiment. It is not the four-worker overlay and must not replace the relay yet.
- The public browser dashboard is a separate HTTP application path. The most recent static-dashboard workflow bypassed MatrixFlow's ingress watchdog, MuxTunnel and packet router. Its failure is not evidence that the internal overlay failed.
- A browser-to-MatrixFlow-routed HTTP/API request is still an explicit missing integration test.

## 2. Scenario results

| Scenario | Status | Evidence and meaning |
|---|---|---|
| Worker accepts direct unsolicited inbound TCP | **Do not rely on it** | Hosted runners are behind NAT/platform isolation and direct inbound attempts timed out. Use outbound worker sessions to the controller instead. |
| Two-worker reciprocal authenticated service route | **PASS** | [Run 52453152051](https://github.com/pirateal/MatrixFlow/actions/runs/52453152051): each worker independently opened a new route to the other; both directions returned 262,180 bytes with SHA-256 verification. The service primitive was the named echo service, not an arbitrary proxy. |
| Four-worker IPv4 packet-switch overlay | **PASS** | [Run 52453152055](https://github.com/pirateal/MatrixFlow/actions/runs/52453152055): four distinct runners; all 12 directed worker-to-worker routes passed; 16,431 bytes per route; 650 packets / 429,696 bytes; zero router drops. |
| Worker startup skew | **PASS** | The four-worker tests deliberately staggered startup (including 0, 15, 30 and 45 second delays); earlier workers continued forwarding while late workers joined. |
| One worker session disconnects | **PASS** | [Run 52460396535](https://github.com/pirateal/MatrixFlow/actions/runs/52460396535): generation 1 all-to-all passed; worker-01 was disconnected; controller degraded and drained generation 1, published a fresh epoch, reauthenticated all four workers, and passed all 12 routes again in generation 2. |
| Pinggy raw-TCP ingress + four-worker overlay + worker recovery | **PASS, ephemeral** | [Run 52461849617](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617): all six jobs passed; four workers authenticated, all 12 routes passed in generations 1 and 2, then worker-01 was disconnected and all four workers rejoined. Both generations reported 648 packets / 428,232 bytes and zero router drops. The controller emitted shutdown-send errors while draining closed sockets; they did not block recovery. |
| Cloudflare Quick Tunnel + four-worker overlay + worker recovery | **PASS, ephemeral** | [Run 52461849622](https://github.com/pirateal/MatrixFlow/actions/runs/52461849622): all six jobs passed; all 12 directed transfers passed before and after the injected worker disconnect, with worker reauthentication and fresh generation identity. |
| Cloudflare ingress process restart / hostname replacement | **PASS in the tested workflow** | [Run 52464302657](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657): all six jobs passed. Logs show generation 1 all-to-all; worker-session loss and reformation into generation 2; then a relay-wide failure after the ingress process was stopped, a new Quick Tunnel hostname, generation 3, all four workers reauthenticated, and all 12 directed routes passed again. Router totals were 648/428,232, 652/431,160 and 650/429,696 packets/bytes for generations 1/2/3, with zero drops. |
| Direct UDP hole-punch between x64 and ARM64 | **PASS for one pair** | [Run 52470056723](https://github.com/pirateal/MatrixFlow/actions/runs/52470056723): 100 authenticated probes and ACKs in both directions in that run; zero invalid/tampered packets. This is peer connectivity, not an IP tunnel or four-worker mesh. |
| Authenticated direct QUIC streams | **PASS for one pair** | [Run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077): four bidirectional streams moved 1 MiB with matching SHA-256; TLS 1.3, run-scoped CA/SAN validation and per-stream HMAC. The measured 1 MiB exchange was about 0.896 s (~9.36 Mbit/s) in this smoke test. |
| Automatic relay-to-direct QUIC migration/fallback | **NOT INTEGRATED** | The relay/direct selector and its transition tests passed [run 52474093652](https://github.com/pirateal/MatrixFlow/actions/runs/52474093652), but the selector is not wired into the live TUN/Mux packet router. No in-flight stream migration or task replay is provided. |
| One bounded reconnect of a deterministic FP4 shard RPC | **LOCAL REGRESSION PASS; hosted event not proved** | Client code retries one lost shard stream once and a local test verifies byte-identical output. The 108-case hosted FP4 report [run 52551716939](https://github.com/pirateal/MatrixFlow/actions/runs/52551716939) passed all hashes, but its JSON report did not aggregate reconnect counters; do not claim that workload exercised reconnect. This retry does not rebuild a lost controller ingress or MuxTunnel session. |
| Slurm / multi-runner workload over overlay | **Correctness passed; speedup not established** | [Run 52462432084](https://github.com/pirateal/MatrixFlow/actions/runs/52462432084) passed all six jobs and matching checksums. Four-node compute critical path was slightly faster than one-node/four-task, but full srun wall time was 11.102 s versus 8.089 s (about 1.37× slower) because of launch and scheduling overhead. A later run [52467026558](https://github.com/pirateal/MatrixFlow/actions/runs/52467026558) passed its 4-host network gate but failed during Slurm completion/configuration; classify that as a scheduler/runtime issue after network readiness. |
| Four-worker Mandelbrot workload | **Exact output passed; performance not passed** | [Run 52471109657](https://github.com/pirateal/MatrixFlow/actions/runs/52471109657): all 12 overlay routes passed and the distributed image matched the serial SHA-256, but distributed wall time was about 31.2 s versus 7.0 s for the serial reference. Transport and per-tile round trips dominated. |
| Public static dashboard via a separate Quick Tunnel | **FAILED PUBLIC VERIFICATION; internal MatrixFlow path not exercised** | [Run 52564825422](https://github.com/pirateal/MatrixFlow/actions/runs/52564825422): local python http.server served the page; Cloudflare allocated a trycloudflare.com URL and its edge connectivity prechecks passed. The public content-verification loop never observed the expected page and failed; the runner then shut down. The step did not print its HTTP code or curl/DNS error, so the exact cause for this run is **undetermined**. Crucially, this workflow did not use ingress_watchdog.py, MatrixFlow's pinned TLS, worker admission, MuxTunnel, or TUN router. |
| Quick Tunnel DNS in separate public-web qualification | **INTERMITTENT / FAILED IN TESTED ATTEMPTS** | [Run 52553744039](https://github.com/pirateal/MatrixFlow/actions/runs/52553744039) and [run 52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180) logged NXDOMAIN for their allocated Quick Tunnel hostnames while Cloudflare's own regional tunnel connections were up. An allocated hostname and a connected cloudflared process therefore do not guarantee public DNS readiness. |
| Pinggy HTTPS browser page in the separate public-web qualifier | **FAILED CONTENT CHECK** | [Run 52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180): the Pinggy hostname resolved, but HTTPS returned HTTP_200_WRONG_PAGE repeatedly. A 200 response is not proof that it reached the intended local origin. This is distinct from the successful raw-TCP Pinggy worker-overlay test. |
| Dynamic DNS public-IP consensus | **PASS, dry-run only** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): 2-of-3 public-IP source consensus passed on a hosted runner. The record update was dry-run only; no provider record was modified. This detected the runner's egress IP, not a reachable service address. |
| DDNS provider adapters and monitor | **23 tests PASS; no live DNS writes** | Cloudflare, DuckDNS, deSEC and No-IP mock/API-contract tests passed. The persistent monitor's debounce, change-only update, rate limit, safe state-file persistence and failure sanitization passed. The systemd unit passed `systemd-analyze verify`. [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013). |
| frp 0.73.0 | **LOCAL PACKAGE PASS on x86-64 + ARM64** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): token-authenticated WebSocket/TLS tunnel carried a 1 MiB HTTPS payload with matching SHA-256 on both architectures. The server and client ran on the same runner; cross-runner relay is not yet qualified. |
| Chisel 1.13.1 | **LOCAL PACKAGE PASS on x86-64 + ARM64** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): authenticated reverse SSH/HTTP tunnel carried the same 1 MiB HTTPS payload/hash on both architectures. This is local package qualification, not a WAN/NAT path result. |
| GOST 3.3.3 TCP + UDP | **LOCAL PACKAGE PASS on x86-64 + ARM64** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): TCP carried 1 MiB HTTPS with matching SHA-256; UDP echoed 128 × 1,200-byte datagrams (153,600 bytes) with matching hash on both architectures. Loopback only; GOST reverse tunnel and remote WAN path remain untested. |
| Bore 0.6.0 local authenticated tunnel | **LOCAL PACKAGE PASS** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): local Bore server/client using a shared secret carried 1 MiB pinned-HTTPS data with matching SHA-256. |
| Bore public relay `bore.pub` | **UNAVAILABLE from tested runner** | [Run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013): client failed to connect to `bore.pub:7835`; no public session was established. Do not classify the public relay as working; local Bore package operation is a separate pass. |
| Browser HTTP request routed through MatrixFlow Mux/TUN to a worker service | **NOT YET QUALIFIED** | The overlay TUN router has a strict stream-type allowlist. The separate reverse_tcp_bridge.py has a named TCP-service registry (currently the test echo service), but there is no verified browser-facing HTTP gateway that accepts an operator request and opens a constrained named-service Mux stream to the worker API. |

### Important distinction: two different Pinggy paths

The successful worker network test uses Pinggy's **raw TCP** endpoint and carries MatrixFlow's pinned inner TLS over the WebSocket byte stream. The failed public-web qualifier tried to use a Pinggy **HTTPS hostname** as a browser URL and received the wrong page. Those are different protocols and different qualification claims. Do not convert a successful tcp://host:port worker relay into a claim that https://host is a working dashboard address.

### Important distinction: the two Cloudflare paths

The MatrixFlow ingress watchdog tests a WebSocket endpoint at /mfrpc and, when configured with the run certificate, verifies the pinned inner TLS handshake before marking the endpoint ready. The static dashboard workflow points a separate Quick Tunnel straight at python http.server. Success of the first path does not imply success of the second, and failure of the second does not invalidate the internal worker overlay.

| HTTPS public-IP and STUN mapping comparison | **PUBLIC-IP comparison passed; local-interface classification withdrawn pending rerun** | [Run 52572571257](https://github.com/pirateal/MatrixFlow/actions/runs/52572571257): both runners obtained 2-of-3 HTTPS IPv4 consensus and valid STUN IPv4 mappings with matching address fingerprints. The reported `private_lan` source class was invalid because the probe sampled a wildcard-bound UDP socket before route selection. Fix: connect the socket to the STUN peer before reading its local address; rerun pending. No DNS writes or inbound probe. |

## 3. What is actually implemented

### Internal packet fabric

- Each worker creates an outbound authenticated session to the controller.
- The controller binds worker identity to a run, branch, commit, active GitHub Actions job, nonce proof, generation and epoch.
- Workers use fixed overlay addresses: worker-01 10.239.0.11, worker-02 10.239.0.12, worker-03 10.239.0.13, worker-04 10.239.0.14.
- The controller routes packets between registered overlay addresses. It validates that source IP matches the authenticated worker, rejects unknown destinations, and applies packet/byte quotas.
- The TUN router accepts ICMP, TCP and UDP, with MTU 1,400. It does not forward the host default route or arbitrary internet traffic.
- MuxTunnel carries bounded, full-duplex logical streams over the authenticated inner TLS 1.3 channel. Graceful shutdown/ACK and unexpected-failure notification have local regression coverage.
- A generation change drains the old overlay, fences stale sessions/opens and reauthenticates all four workers with a fresh epoch. Treat a new generation as a new security session.

### Ingress watchdog

- ingress_watchdog.py supports Cloudflare Quick Tunnel and Pinggy raw TCP process supervision.
- It publishes the endpoint only after a public WebSocket upgrade reaches the MatrixFlow controller origin. With a TLS certificate configured, it also requires the pinned inner TLS handshake.
- It atomically publishes provider, generation, status and URL state for the controller supervisor.
- It can restart an ingress process and move to a configured one-time fallback provider after its restart limit. **The Pinggy-to-Cloudflare provider-fallback option is present in the workflow/configuration but is not yet backed by a completed hosted provider-switch qualification.**
- A provider hostname/port is transport location only. Worker identity and authorization are still enforced inside MatrixFlow.

### Direct UDP/QUIC

- STUN candidate exchange and synchronized UDP punching are demonstrated for one x64/ARM64 pair.
- QUIC adds TLS 1.3 and authenticated bidirectional application streams for that same pair.
- The adaptive relay/direct selector is a tested state machine only. It is not yet the live transport manager.
- Keep the controller relay as the default and fallback. Do not move TUN, Slurm, or durable work queues onto direct QUIC yet.

## 4. Symptom-to-layer diagnostic guide

Use this sequence. Do not skip ahead based on a green tunnel process.

| Observation | What it proves | What it does not prove | Next check |
|---|---|---|---|
| Local curl http://127.0.0.1:PORT/ gets the expected content | Local origin process is serving the expected page | Public DNS, edge routing, WebSocket upgrade, worker/API access | Test hostname DNS and public HTTP separately |
| Tunnel process prints a URL | Provider allocated a candidate endpoint | DNS is published, browser reaches the origin | Resolve the exact public hostname with system DNS and an independent DNS-over-HTTPS resolver |
| Provider reports region/edge TCP or HTTP/2 connected | Runner can connect outbound to provider edge | Public hostname points back to the tunnel/origin | Probe the exact public hostname from outside the runner |
| Hostname resolves | DNS returns an address | Correct tunnel is attached or correct content is served | Fetch a known path and validate status, headers and exact content marker |
| Public HTTP returns 200 | An HTTP server answered | It is the intended page; it may be an admin/default page | Check a unique body marker and expected build/version ID |
| Public WebSocket returns 101 | Edge reaches the controller WebSocket origin | Inner TLS pin, worker identity, Mux OPEN or packet routing | Complete pinned TLS and worker-auth tests |
| Pinned inner TLS passes | Client reached the controller holding the run-specific private key | Worker is authorized or route is open | Validate run/job identity and HMAC proof |
| Worker authenticates and MuxTunnel opens | Worker session is admitted | TUN link and every peer route function | Verify TUN READY and 12 directed transfers with hashes |
| 12 routes pass in one generation | Four-worker overlay works now | It survives worker or ingress failure | Inject a fault; require a new epoch and all workers to rejoin |
| Overlay recovers | The tested failure recovered | Controller-process failure or task durability | Separately test controller restart, queue replay and task idempotency |
| Dashboard HTML loads | Browser can read the UI | Live telemetry, service assignment, Ollama actions, or agent tool calls | Test authenticated /api/v1/status and one harmless audited command end-to-end |

**Diagnostic output must be specific.** Public-ingress qualification should record, per attempt: resolver name, A/AAAA/CNAME answer or DNS error, curl exit code, HTTP status, redirect target, response content marker, elapsed time, and origin access-log observation. Do not log tokens, private keys, rendezvous secrets or private worker endpoint addresses. Failed run 52564825422 used the earlier verifier, which hid the curl exit/error and HTTP status. This was corrected in the separate Swarm UI branch by commit [6f01270](https://github.com/pirateal/MatrixFlow/commit/6f01270eb345318176efeb9e1ba81bc6c72ad1af): the next attempt logs DNS, curl exit, status, redirect, remote IP, elapsed time, body marker and local-origin requests. Run [52567054021](https://github.com/pirateal/MatrixFlow/actions/runs/52567054021) started with the corrected workflow; at the time of this update its public verification step was still running, so no new browser address is certified.

## 5. Dashboard integration: required architecture and acceptance tests

The browser must not speak the worker Mux protocol and must not reach worker ports directly. Put an explicitly authorised HTTP gateway at the controller edge:

Browser
  -> HTTPS / authenticated operator session
  -> Public ingress (provider is replaceable)
  -> Controller HTTP gateway
       authentication, role policy, request limits, audit ID
       static UI + same-origin API
       named Mux service stream (not arbitrary host/port)
  -> MatrixFlow controller / authenticated worker sessions
  -> fixed service allowlist + current generation/epoch
  -> Worker service (for example telemetry API / Ollama broker)

For the first useful web milestone, serve the static dashboard and API gateway on the controller. Route only the telemetry/model-control API to a named worker service through MuxTunnel. Do not expose Ollama's 11434, worker RPC, SSH, TUN addresses, API keys or arbitrary proxy targets.

Required tests, in this order:

1. **Local gateway contract:** GET / returns the expected UI marker; GET /healthz reports gateway readiness; GET /api/v1/status returns schema-valid live data with controller ID, overlay generation, and worker IDs. A static server returning HTML alone is not sufficient.
2. **Named worker API route:** the gateway opens only a configured service name such as ops-telemetry on an admitted worker. Verify response bytes/hash and request correlation ID. Reject unknown service names, unregistered worker IDs, arbitrary host/port fields, stale generation/epoch, oversized headers/body and unauthenticated callers.
3. **Browser ingress:** from outside the runner, request /, /healthz and /api/v1/status; verify the exact build marker and live worker data. Do not publish the URL until every request succeeds.
4. **Command safety:** enable one harmless, read-only action first. Any state-changing action must pass operator authentication, role policy, CSRF/origin validation, audit logging, bounded timeout and idempotency-key handling. Keep placement/start/stop controls disabled until this broker exists.
5. **Failure/recovery:** stop the ingress process and separately kill one worker session. Require a new tunnel generation when the provider endpoint changes, a new overlay epoch when worker sessions are reformed, a browser-visible bounded offline/reconnecting status, and a successful read-only API request after recovery.
6. **Provider comparison:** run exactly the same browser HTTP acceptance against Cloudflare Quick Tunnel and Pinggy HTTP/raw-TCP modes. Record DNS, response identity and latency. Do not infer HTTPS support from the raw-TCP worker test.
7. **Stability:** keep the runner alive for the full intended demo interval; poll /healthz and /api/v1/status from an external client. Capture uptime, error rate, reconnect count and origin logs. Quick tunnels on hosted runners are temporary demos, not a persistent service.

## 6. Not yet demonstrated — do not claim

- Browser HTTP/API request routed through the MatrixFlow named-service Mux path to a worker.
- A complete public HTTPS dashboard on a stable named hostname with access control.
- Successful hosted Pinggy-to-Cloudflare provider failover using the watchdog's fallback option.
- Four-worker direct UDP/QUIC mesh or automatic relay-to-direct/failback.
- Full ICE candidate selection, TURN relay or NAT-rebinding recovery.
- Controller-process failover or durable task/message queue replay across controller loss.
- Exactly-once workload execution or replay of non-idempotent in-flight commands.
- Production service persistence on a cycling GitHub-hosted runner.

## 7. Recommended next engineering order

1. Fix the public HTTP qualifier's diagnostics so every failed attempt says whether it was DNS, connect/TLS, HTTP status, redirect, wrong content, or origin miss.
2. Build the controller HTTP gateway as a separate application endpoint; keep /mfrpc for worker transport.
3. Add a narrow, generation-bound named Mux service for the dashboard telemetry API. Start with GET-only status/capability reads.
4. Prove the local gateway-to-worker API route before involving Cloudflare or Pinggy.
5. Run public browser HTTP acceptance against each ingress provider using the exact same expected content and API checks.
6. Inject both worker-session failure and provider-process failure; verify route restoration and audited browser-visible recovery.
7. Only then enable authenticated command actions and Ollama model operations. Keep provider selection replaceable and keep the relay as the internal fallback.

## 8. Source of truth and linked implementations

- [Internal Runner Network Security Design](INTERNAL_RUNNER_NETWORK_SECURITY.md)
- [Networking Achievement Ledger](ACHIEVEMENT_LEDGER.md)
- [Overlay recovery protocol](../../experiments/network_node/OVERLAY_RECOVERY_PROTOCOL.md)
- [Adaptive transport design](ADAPTIVE_TRANSPORT_DESIGN.md)
- [TUN/Mux overlay](../../experiments/network_node/tun_mux_overlay.py)
- [Ingress watchdog](../../experiments/network_node/ingress_watchdog.py)
- [Reverse TCP bridge and named-service prototype](../../experiments/network_node/reverse_tcp_bridge.py)
- [Virtual port/service registry](../../experiments/network_node/virtual_port_map.py)
- [Failed standalone dashboard runner attempt](https://github.com/pirateal/MatrixFlow/actions/runs/52564825422)
- [Latest clean static swarm-dashboard PR](https://github.com/pirateal/MatrixFlow/pull/570) — separate draft UI branch; not merged or connected to the live worker API.
