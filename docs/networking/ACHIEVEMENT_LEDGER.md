## 2026-12-30 low-latency TCP socket baseline hardening

Commits on `matrixflow-internal-network-secure-v1`:
- `f55cccd4c10e3e2c87a19fa60667c0e9bef24664`: add a shared TCP socket tuner to the experimental TLS reverse-link `tcp_mux_fabric.py` controller and worker sockets, before TLS wrapping.
- `62596e0da06e4081ed0135ba26b77d63f365862d`: add a real TCP-socket regression check for `TCP_NODELAY` and `SO_KEEPALIVE`.
- `394d4bfbe5654b796635bef1379a2c85c44fe859`: add `.github/workflows/matrixflow-network-latency-preflight.yml` for x86-64 and ARM64.

Socket policy:
- `TCP_NODELAY=1` avoids Nagle delays for small OPEN/ACK/control writes.
- `SO_KEEPALIVE=1`, with Linux keepalive idle/interval/count set to 30/10/3 when supported, is a secondary dead-peer detector. MatrixFlow Mux heartbeats remain the primary liveness signal.
- Platform-specific keepalive options are guarded; unsupported options are skipped.
- The TLS reverse-link fabric remains allowlist-routed; no arbitrary proxy or public ingress was added.

Hosted validation:
- [Network latency preflight run 52735624545](https://github.com/pirateal/MatrixFlow/actions/runs/52735624545): x86-64 and ARM64 jobs both passed. Both compiled the transport, passed relay/direct path-fencing tests, passed the low-latency socket-option and reciprocal TLS/Mux fabric integration test, and passed the existing Mux regression suite.
- [Secure network preflight run 52735585556](https://github.com/pirateal/MatrixFlow/actions/runs/52735585556): existing TLS, Mux, routing, overlay, ingress, direct UDP/QUIC, adaptive-path and Slurm policy preflight passed.

Qualification boundary:
- This is a correctness-checked socket configuration improvement in the experimental `tcp_mux_fabric` transport. The new workflow's two-worker fabric test is a local-process integration test on each architecture, not a remote-runner WAN benchmark.
- No end-to-end latency reduction or throughput increase is claimed yet. The existing primary WebSocket/TLS overlay already enables TCP_NODELAY in `secure_tls_stream.py`; the next performance work must benchmark the actual hosted relay/TUN path and the direct QUIC path under identical payload sizes, stream counts and host pairs before changing the primary data plane.

## 2026-12-30 read-only NAT path comparison — x86-64 and ARM64

[Run 52572571257](https://github.com/pirateal/MatrixFlow/actions/runs/52572571257) passed both `nat-path-diagnostic` jobs.
- HTTPS public IPv4 detector reached 2-of-3 consensus on both runners.
- STUN Binding Success response received on both runners.
- HTTPS-observed and STUN-mapped address fingerprints matched.
- The original `private_lan` local-interface label is withdrawn: the code had sampled the wildcard UDP bind before route selection. The HTTPS/STUN address-fingerprint match remains valid.
- No raw address or mapped port was exposed in the report.
- No DNS records were written and no inbound probe was attempted.

Conclusion: the runners are using outbound NAT. The public address is an egress/NAT candidate, not a demonstrated inbound service address. Do not create DDNS records for ephemeral GitHub runners. Keep reverse tunnels or MatrixFlow's authenticated controller relay for those workers.

## 2026-12-30 Dynamic DNS and tunnel-package lab — passed with scope boundaries

Combined hosted qualification [run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013), workflow `.github/workflows/matrixflow-dynamic-dns-and-tunnel-lab.yml`, completed successfully.

- DDNS unit/preflight: **23 tests passed**. Covers Cloudflare, DuckDNS, deSEC and No-IP provider request contracts; 2-of-3 IP-source consensus; debounce, rate limit, change-only updates, state-file identity, safe error records and dry-run. `systemd-analyze verify` passed for the new service unit.
- A hosted-runner public-IP detection command got an independent 2-of-3 consensus and ran in dry-run mode. **No DNS provider was called and no DNS record was changed.** The resulting runner egress address must not be published as a permanent host because the runner remains behind the hosted platform's networking boundary.
- Dynamic DNS implementation:
  - `experiments/network_node/dynamic_dns.py`: Cloudflare, DuckDNS, deSEC and No-IP adapters; private-address guard; 2-of-3 public-IP consensus; change-only Cloudflare updates and response verification.
  - `experiments/network_node/dynamic_dns_agent.py`: persistent monitor with two-observation debounce, rate limiting, atomic state and dry-run.
  - `experiments/network_node/systemd/matrixflow-ddns.service` and `matrixflow-ddns.env.example`: persistent-host service template. Requires an owned reachable hostname and operator-managed secret before live deployment.
- frp 0.73.0 and Chisel 1.13.1 passed pinned binary checksum and package tests on x86-64 and ARM64. Both carried 1 MiB HTTPS payloads with SHA-256 `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`.
- GOST 3.3.3 passed on x86-64 and ARM64: 1 MiB TCP HTTPS payload with the same hash; 128 UDP echo datagrams × 1,200 bytes (153,600 bytes) with SHA-256 `05814e4d0d81219a4529492be626e3bd687a667f066b9f1b2bda7850697458bf`.
- Bore 0.6.0 passed a local authenticated-server 1 MiB HTTPS tunnel with SHA-256 `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`. Its optional public relay could not connect to `bore.pub:7835` from the hosted runner; no public relay session was established.

Qualification boundary: frp, Chisel, GOST and Bore were tested as local server/client processes on one runner at a time. These tests prove package configuration and byte correctness on both architectures, not cross-runner WAN/NAT routing or persistent failover. Keep the MatrixFlow Mux/TUN router as authoritative route and identity policy.

Next package gates: cross-runner Chisel/frp/GOST paths through an independently-qualified TCP ingress; GOST reverse mode; frp UDP and Chisel SOCKS5 UDP; injected disconnect/reconnect and provider fallback; then compare latency/throughput against MatrixFlow MuxTunnel using the same payload and host pair.

## 2026-12-30 dashboard ingress diagnostic follow-up

- Updated the standalone Swarm dashboard runner verifier on branch `matrixflow-swarm-web-clean-v1`, commit [6f01270](https://github.com/pirateal/MatrixFlow/commit/6f01270eb345318176efeb9e1ba81bc6c72ad1af).
- The verifier now records DNS resolution, curl exit/error, HTTP status, redirect target, remote IP, elapsed time, expected body marker, and local-origin request logs.
- Follow-up [run 52567054021](https://github.com/pirateal/MatrixFlow/actions/runs/52567054021) started from that commit. The local server and Quick Tunnel URL-publication steps passed; public dashboard content verification was still in progress at the last check. No browser URL is claimed until that check completes successfully.
- This remains a separate static HTTP demo. It is not yet routed through MatrixFlow Mux/TUN and exposes no private worker or Ollama API.

## 2026-12-30 network scenario review and dashboard ingress diagnosis

The scenario matrix is now recorded in [NETWORK_SCENARIO_MATRIX.md](NETWORK_SCENARIO_MATRIX.md). It classifies each provider, transport, worker-recovery and workload scenario as hosted-passed, locally tested, failed, or not yet qualified.

Confirmed hosted evidence reviewed for this update:
- [Pinggy raw-TCP four-worker recovery, run 52461849617](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617): all six jobs passed; four workers completed 12 directed routes in generations 1 and 2; each transfer carried 16,431 bytes with SHA-256; router dropped zero packets.
- [Cloudflare four-worker worker-session recovery, run 52461849622](https://github.com/pirateal/MatrixFlow/actions/runs/52461849622): all six jobs passed; all four workers rejoined a fresh generation and restored all 12 directed routes.
- [Cloudflare ingress restart / replacement hostname, run 52464302657](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657): all six jobs passed. Controller logs show three generations; a worker disconnect caused generation 2, then an ingress-process interruption and new Quick Tunnel hostname caused generation 3. All four workers reauthenticated and all 12 routes passed in every generation; the logged router totals were 648, 652 and 650 packets, with zero drops.
- [Direct UDP pair, run 52470056723](https://github.com/pirateal/MatrixFlow/actions/runs/52470056723) and [direct QUIC pair, run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077): passed for one x64/ARM64 pair only; they do not establish a four-worker direct mesh.
- [Standalone static Swarm dashboard attempt, run 52564825422](https://github.com/pirateal/MatrixFlow/actions/runs/52564825422): local HTTP origin worked and Cloudflare allocated a Quick Tunnel hostname, but public content verification failed. The step did not record the actual curl exit/error or HTTP status, so the root cause for that particular attempt remains undetermined. It bypassed MatrixFlow ingress watchdog, inner TLS, MuxTunnel and TUN routing; do not classify it as an overlay regression.

The separate public-web qualifier provides concrete prior DNS/content failures: [run 52553744039](https://github.com/pirateal/MatrixFlow/actions/runs/52553744039) logged NXDOMAIN for the allocated Quick Tunnel hostname while Cloudflare's regional tunnel connections passed; [run 52555072180](https://github.com/pirateal/MatrixFlow/actions/runs/52555072180) again logged Quick Tunnel NXDOMAIN, then resolved the Pinggy HTTPS hostname but received HTTP 200 with the wrong page. The successful Pinggy worker-overlay test uses a raw TCP endpoint with MatrixFlow's pinned inner TLS; it is not evidence that Pinggy's HTTPS browser URL serves the dashboard.

Outstanding gates:
1. Public browser HTTP/API request through a controller HTTP gateway and a named Mux service to a worker.
2. Hosted Pinggy-to-Cloudflare provider failover through the watchdog.
3. Live relay/direct QUIC integration and four-worker direct mesh.
4. Controller-process failover and durable/idempotent task replay.

The static-dashboard workflow should log resolver answers, curl exit status, HTTP status, redirect target, a unique body marker, and whether the request reached the local origin on every attempt. Do not repeat a generic verification run that cannot identify its failure layer.

## Distributed FP4 108-case hosted qualification PASSED — 2026-12-29

Hosted workflow [run 52551716939](https://github.com/pirateal/MatrixFlow/actions/runs/52551716939), commit \`38f74623aa41d06fcc37016f0a73c77ca8086e14\`, completed successfully. Preflight, controller, and all four worker jobs passed.

Artifact:
- FP4 report artifact ID \`18158701257\`, name \`matrixflow-distributed-fp4-52551716939\`, 23,586 bytes.
- Mandelbrot artifact ID \`18156514554\`, name \`matrixflow-mandelbrot-52551716939\`, 1,273,365 bytes.
- FP4 report: 108/108 cases PASS; \`all_hashes_match=true\`; every distributed output matched the single-worker native C reference and SHA-256.
- Matrix: 2 modes (\`lut2\`, \`alu4\`) × 6 logical working sets (4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB) × 3 requested work scales (1×, 4×, 16×) × 3 worker counts (1, 2, 4).
- Fixed partition: 16 shards per case, four compute slots per worker. Worker counts are compared against the matched one-worker full-path baseline. Small working sets are capped by the native kernel's 4096-repeat quota; report \`effective_work_scale\` rather than assuming all requested scales were reached.
- Four-worker full-path time ranged from approximately 0.156 s to 0.435 s across the 36 four-worker cases. The best four-worker ratio was 0.666× (about 33% slower than the matched one-worker full-path baseline), on \`lut2\`, 1 MiB, requested/effective 16×. No distributed speedup was demonstrated.
- The \`alu4\` four-worker ratios were particularly weak (median about 0.084× at requested 16×); \`lut2\` scaled better with larger work (median about 0.44× at requested 16×), but still remained slower than one worker.
- The report's worker counters show four remote RPC calls per remote worker in the four-worker cases (one request per slot). Thread-local Mux streams are reused across cases, but the current four-worker partition does not reuse a stream for a second shard within the same case.
- This is an exactness and end-to-end integration milestone, not a performance milestone. Network/Mux request latency, per-case scheduling, C-kernel time, and worker contention must be separated before tuning.

Reconnect qualification boundary:
- The bounded one-reconnect client path and a deterministic local regression test are present in the tested commit.
- The 108-case artifact does not record a reconnect event counter, so this run does not prove that a reconnect was exercised during the hosted workload. It proves normal-path completion with the reconnect-capable client.
- The earlier claim that the report already included per-shard \`reconnect_attempts\` was premature: the client return value has the field, but the case aggregator did not yet aggregate it into the JSON report. Fix this before using hosted metrics to claim reconnect behaviour.
- This stream retry still does not recreate a failed controller ingress or a lost controller-to-worker MuxTunnel session. Full ingress re-registration/failover remains separate work.

Next engineering actions:
1. Add per-worker report counters for reconnect attempts and per-case stream/session opens/reuses; ensure the schema reflects actual client results.
2. Benchmark controlled 1/2/4 slots and compare the current four parallel streams per remote worker against a bounded batched/pipelined stream design.
3. Profile controller-side wall time, per-shard RTT, worker compute time, and queue wait separately. Preserve the single-worker matched baseline.
4. Add an ingress failure-injection test that forces a new tunnel generation and proves authenticated worker re-registration; do not confuse this with a broken individual shard stream.
5. Do not claim distributed speedup until repeated complete hosted cohorts demonstrate it.

## FP4 shard RPC reconnect hardening — implemented, local regression covered

Commits:
- \`6d6e9e0e0d6def546c6f63b6cbbf2c2d724aa57e\`: add one bounded reconnect after transport loss in FP4 shard RPC.
- \`166aa88745e15a2299480d3e8b64a3dbce80d599\`: add deterministic reconnect regression test.

The worker-side FP4 kernel is deterministic and stateless. A shard request can therefore be replayed once with the same task ID if the authenticated Mux stream is lost while sending or receiving. The client discards the failed per-thread/per-worker socket, asks the existing authenticated stream opener for a fresh Mux stream, and resends the exact same request. It does not retry worker rejection, malformed response metadata, quota errors, identity mismatches, or SHA-256 failures. There is no unbounded retry loop.

The local regression deliberately supplies a dead first socket, then a real local shard service, and requires byte-identical output after exactly one reconnect. Successful client results carry \`reconnect_attempts\`; aggregation into the hosted JSON report is a follow-up item, not yet a verified report field.

A replay can cause duplicate deterministic computation if the worker completed the request but the response was lost. It cannot cause duplicate state mutation; the current FP4 shard service has no task-side effects.


# MatrixFlow Networking Achievement Ledger

**Branch:** `matrixflow-internal-network-secure-v1`  
**Last verified:** 2026-12-29 12:27 UTC

**Purpose:** Durable engineering record. Read this before repeating networking work. Keep this file updated whenever a milestone is implemented, tested, regresses, or is superseded.

## Direct QUIC transport PASSED — 2026-12-29

Hosted qualification: [run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077) completed successfully on separate `ubuntu-x64` and `ubuntu-arm64` runners. Both jobs passed the local QUIC preflight, coordinated direct UDP connectivity, and the direct QUIC data exchange.

Transport and identity:
- Pinned `aioquic==1.10.0`, using QUIC over UDP with TLS 1.3 and ALPN `matrixflow-quic/1`.
- Reused the same bound UDP socket that completed STUN and simultaneous UDP punching, preserving the tested NAT mapping.
- The ARM64 worker created an ephemeral CA and server certificate with a DNS SAN for `ubuntu-arm64`. The CA trust anchor was carried in the X25519/HKDF-derived, AES-GCM-sealed run-specific rendezvous record; the x64 client validated the server certificate and name.
- Each QUIC bidirectional stream was also authenticated with an HMAC-SHA256 first frame using the pairwise run key, bound to the run session and QUIC stream ID. Unit tests reject the wrong key, session, stream ID, and truncated authentication frame. The latest hosted run uses this HMAC-protected stream implementation.
- The server waited for per-stream application acknowledgements before closing, avoiding loss of final echoed data during connection teardown.

Hosted result:
- Four bidirectional streams completed: **1,048,576 bytes** (4 × 256 KiB).
- All four SHA-256 values matched between client and server. The complete digest set was:
  - `d30acb94f212de477887740d9a82bc08e6a637feb9585ba6b08569cb1ad65974`
  - `985d59aafee8cfa93ec6ee641fe86e54e640069256be4b8292f14f42f1cfa2d4`
  - `a816a705a9b0a718579ffc44a0151efe61588e3488b0b66ec62962c8107de015`
  - `90be72c6e2cb8efb7c9ab24ace82dcdc1f96b70a95aadf7ee0c719c02e7c3293`
- TLS/QUIC handshake: **135.395 ms** (listener coordination delay excluded).
- QUIC PING RTT: **65.678 ms p50**, **65.855 ms p95**.
- Client measured **0.8959 s** for the 1 MiB stream exchange, approximately **9.36 Mbit/s** in this one-run smoke test.
- The accompanying direct UDP probes sent 100 packets per side. One side received 99/100 peer probes and 99/100 ACKs (1% observed probe loss); the other received 100/100 peer probes and ACKs. No invalid or tampered packets were accepted. QUIC stream delivery and hashes still completed fully.

The code path is experimental and remains a **two-host pair qualification**, not a four-worker direct QUIC mesh or a general ICE implementation. It does not yet implement relay-to-direct migration, automatic QUIC-to-MuxTunnel fallback, TURN, or recovery of QUIC sessions after NAT rebinding. Keep the established TLS 1.3 WebSocket/MuxTunnel controller relay as the default and required fallback until those behaviours are separately implemented and tested. This run proves one direct QUIC session can be formed over the tested direct UDP path and can carry authenticated, multiplexed, integrity-checked application streams.

## Direct UDP peer connectivity PASSED — 2026-12-29

Hosted qualification: [run 52470056723](https://github.com/pirateal/MatrixFlow/actions/runs/52470056723) completed successfully with both independent worker jobs:

- `ubuntu-x64` and `ubuntu-arm64` ran on separate GitHub-hosted machines.
- Both exchanged ephemeral X25519 public keys through the run-scoped GitHub rendezvous.
- Both derived the same pairwise key locally using X25519 and HKDF-SHA256; the shared secret was never placed in a workflow output.
- STUN candidate endpoint records were encrypted with AES-256-GCM before they were written to the GitHub issue comment. The candidate records were bound to the run ID, attempt, repository, commit, and active worker job.
- The workers agreed a punch time and simultaneously sent authenticated UDP probes directly to the peer's STUN-mapped IPv4 endpoint. GitHub HTTPS was used only for control-plane rendezvous; it did not relay the UDP probe datagrams.

Measured results:

| Metric | ubuntu-x64 | ubuntu-arm64 |
|---|---:|---:|
| Probe datagrams sent | 100 | 100 |
| Peer probes received | 100 | 100 |
| Authenticated ACKs received | 100 | 100 |
| Packet loss (ACK basis) | 0% | 0% |
| Invalid/tampered packets | 0 | 0 |
| RTT p50 | 37.788 ms | 37.779 ms |
| RTT p95 | 38.124 ms | 37.955 ms |
| Mean absolute consecutive RTT variation | 0.125 ms | 0.102 ms |

Both workers reported `direct_udp_success: true`. The test ran for approximately 25 seconds and transferred only synthetic probe/ack payloads. The public STUN-mapped endpoint addresses were kept out of logs and artifacts; artifacts contain redacted inventory and summary metrics.

Security and qualification boundary:

- This proves one coordinated direct-UDP path between the tested x64 and ARM64 GitHub-hosted runner pair. It does not establish that arbitrary GitHub runner pairs, all NAT types, or all regions are directly reachable.
- This UDP probe by itself is not an IP tunnel. A later hosted qualification (see the Direct QUIC section immediately above) did use the proven direct UDP socket for a real authenticated QUIC stream exchange. No MatrixFlow workload/Slurm or full TUN traffic has yet been migrated to that direct QUIC path.
- STUN server-reflexive endpoints alone do not prove reachability; the success claim relies on receiving authenticated peer probes and acknowledgements in both directions.
- Keep the pinned TLS 1.3 controller-relay/MuxTunnel/TUN path as the default and required fallback. The direct QUIC pair test is now complete, but seamless relay-to-direct upgrade, QUIC reconnect, automatic failback, and four-worker direct mesh qualification remain the next transport tasks.
- The probe uses a single public STUN server and synchronized endpoint-independent UDP punching. It is not a complete ICE implementation and does not yet cover TURN, multi-candidate ICE checks, or four-worker direct UDP/QUIC mesh qualification.

Implementation and test coverage:
- `direct_udp_probe.py`: ephemeral X25519/HKDF pairwise key derivation, AES-GCM endpoint sealing, run-scoped rendezvous lookup, active GitHub Actions job identity checks, synchronized punch time, authenticated probe/ack packets and RTT/loss measurements.
- `direct_udp_probe_test.py`: 13 unit tests passed on both architectures, covering X25519 agreement and run scoping, AES-GCM tamper/wrong-key/version rejection, worker-job identity checks, packet authentication, direction, and sequence integrity.
- Companion secure network preflight [run 52470056713](https://github.com/pirateal/MatrixFlow/actions/runs/52470056713) passed all existing TLS, multiplexing, route-policy, four-client TUN, generation-fencing and Slurm policy tests.

## Pinggy raw TCP ingress experiment — 2026-12-29

Pinggy was not previously implemented in MatrixFlow. It has now been added as an **opt-in alternate ingress** for the existing authenticated overlay; the default Cloudflare Quick Tunnel workflow remains unchanged.

Implementation commits:
- `4cacd0a6bae5f96756b2fac07a8a18ef8fdda09c`: allow an explicitly opted-in `ws://` rendezvous endpoint only when the MatrixFlow pinned inner TLS fingerprint is still required.
- `6f6f2878a70d9f6c6ff3cb7fa50b8b82cdac7a9e`: add the worker `--allow-plain-ws` switch; the switch does not disable MatrixFlow TLS 1.3 pin validation.
- `79a21af89c08c22554e60a404862e41597eb793e`: add policy tests for raw TCP relay rendezvous.
- `8bc876a50b002494a1cb3f69202f87fb6be1345e`: add `.github/workflows/matrixflow-pinggy-four-worker-recovery.yml`, a separate four-worker/two-generation fault-injection qualification workflow.
- `e7ce8700ced84a3003bf1d05899652ae1ed6a7e5`: fix Python test line continuations found by the first hosted preflight.

Security boundary: Pinggy forwards raw TCP bytes through an SSH reverse tunnel. MatrixFlow then runs its own pinned TLS 1.3 over the WebSocket byte stream; GitHub token proof, MuxTunnel control/data, and overlay traffic remain inside the pinned TLS session. The public TCP endpoint must not be treated as an authenticated application endpoint by itself.

Hosted qualification:
- [Pinggy run 52461795742](https://github.com/pirateal/MatrixFlow/actions/runs/52461795742) failed at preflight because the newly added test file had an escaped line-continuation syntax error. Controller and worker jobs were skipped; no Pinggy network result was obtained.
- The syntax was corrected in commit `e7ce8700ced84a3003bf1d05899652ae1ed6a7e5`.
- **[Pinggy run 52461849617 PASSED](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617): all six jobs succeeded.** The real ephemeral TCP endpoint was allocated; all four runners authenticated and passed all 12 directed routes in generation 1; worker-01 was deliberately disconnected; the controller degraded/drained the old generation and published generation 2 with a new epoch; all four workers re-authenticated, re-established their TUN links, and passed all 12 generation-2 directed routes. Each directed transfer carried 16,431 bytes with the expected SHA-256. Both generations reported 648 packets / 428,232 bytes and zero router drops. All four workers emitted `WORKER_ALL_GENERATIONS_COMPLETE` for generation 2 and their jobs completed successfully.
- The Pinggy controller log did emit socket-close diagnostics while draining the failed generation (including failed shutdown sends on already-closed sockets). They did not affect generation-2 recovery or traffic, but graceful-close diagnostics remain cleanup work before a production claim.
- Companion [Cloudflare standard four-worker run 52461849585 PASSED](https://github.com/pirateal/MatrixFlow/actions/runs/52461849585): all six jobs succeeded, four workers authenticated, all 12 directed routes passed with 16,431 bytes and SHA-256 each, and the router reported 648 packets / 428,232 bytes with zero drops.
- [Cloudflare automatic-recovery run 52461849622](https://github.com/pirateal/MatrixFlow/actions/runs/52461849622) passed preflight and remained in progress at the time of this entry; it is the independent recovery qualification on the established Cloudflare ingress.
- [Secure four-runner Slurm benchmark run 52462432084](https://github.com/pirateal/MatrixFlow/actions/runs/52462432084) passed preflight and started controller plus four worker jobs. The earlier attempt 52462317082 failed before networking due a test-file import typo, corrected in commit `561175469059efbac15cb516666a36a78dccdb06`.

Constraints from Pinggy's current documentation:
- Free TCP tunnels have a 60-minute timeout and allocate a changing host/port on reconnection; they are appropriate for ephemeral qualification, not stable cluster operations. See [Pinggy TCP tunnel docs](https://pinggy.io/docs/tcp_tunnels/) and [usage](https://pinggy.io/docs/usages/).
- Keep Cloudflare as the established path until Pinggy passes equivalent four-worker bidirectional routing and injected-disconnect recovery.
- Do not use Pinggy as the production edge or assume its random endpoint survives reconnects.

Next acceptance evidence for run 52461849617: endpoint allocation, four authenticated workers, generation-1 12 directed TCP routes and hashes, injected worker disconnect, controller generation 2/new epoch, all four re-authentications, all 12 generation-2 routes and hashes, zero router drops, all workers cleanly complete, and all six jobs successful.

# MatrixFlow Networking Achievement Ledger

**Branch:** matrixflow-internal-network-secure-v1  
**Last verified:** 2026-12-29 07:08 UTC  

**Purpose:** Durable engineering record. Read this before repeating networking work. Keep this file updated whenever a milestone is implemented, tested, regresses, or is superseded.

## Secure four-runner distributed Slurm benchmark PASSED — 2026-12-29

Hosted qualification: [run 52462432084](https://github.com/pirateal/MatrixFlow/actions/runs/52462432084) completed successfully with all six jobs (preflight, controller, and four workers).

The workload ran through the secure Cloudflare WebSocket ingress and MatrixFlow authenticated IPv4 TUN overlay. Slurm/MUNGE configured four independent Ubuntu 24.04 runner VMs, registered as worker-01 through worker-04. Each reported four visible logical CPUs. The benchmark ran 3,000,000,000 iterations per segment, 12,000,000,000 total. One warm-up and three measured repetitions were run in serial, one-node/four-task, and four-node/four-task modes. All four checksums matched across every mode:
- Segment 0: `aeb181a2bd0e9c15`
- Segment 1: `77dffd6591e2edab`
- Segment 2: `44c1945b184d7706`
- Segment 3: `5614a2ea377f43d1`

Median compute critical paths:
- Serial one task: 29.478 s.
- One runner, four tasks: 7.996 s.
- Four runners, four tasks: 7.370 s.

Derived compute-only ratios:
- Four nodes vs serial: 4.00×.
- Four nodes vs one-node/four-task: 1.085× (about 8.5% faster).

Median full `srun` wall times:
- Serial: 40.883 s.
- One node/four tasks: 8.089 s.
- Four nodes/four tasks: 11.102 s.

The four-node run therefore beat serial compute substantially and beat the one-node parallel critical path modestly, but its end-to-end wall time was about 1.37× slower than one-node/four-task because it incurred 3.732 s estimated launch/scheduling overhead versus 0.092 s locally. Do not claim distributed execution always speeds up jobs. Larger compute-per-task or more communication-efficient workloads are required to amortize orchestration cost.

The workers all emitted `SLURM_OVERLAY_WORKER_PASS`; worker-01 reported `MATRIXFLOW_SLURM_BENCHMARK_PASS`, the controller received the result, and all three peer workers acknowledged completion.

## Cloudflare and Pinggy worker-disconnect recovery — confirmed

In addition to the earlier recovery run 52460396535:
- [Pinggy raw TCP recovery run 52461849617](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617) passed all six jobs and completed two full generations across four hosted runners.
- [Cloudflare recovery run 52461849622](https://github.com/pirateal/MatrixFlow/actions/runs/52461849622) passed all six jobs and completed two full generations across four hosted runners.
- Both transports carried all 12 directed transfers in each generation, 16,431 bytes each with SHA-256 verification, all four workers reauthenticated to the new generation, and all workers completed successfully.
- These runs establish equivalence for the tested four-node worker-disconnect recovery path. Pinggy remains an experimental temporary ingress; Cloudflare Quick Tunnel remains the established baseline. Neither is a production named tunnel configuration.

## Failure-quorum isolation correction — 2026-12-29

Hosted recovery logs exposed a controller lifecycle defect: after the first MuxTunnel failure set `generation_failed`, every worker's socketserver handler returned from `handle_worker`. The server then closed the other three healthy worker sockets. The controller consequently counted a single worker fault as four failed links and emitted a false `relay_wide=true`.

This did not break the worker-recovery traffic test, but it invalidated the distinction between an isolated worker fault and a real ingress outage. The handler lifecycle has been corrected:
- Commit `ee582b6f7381e62fdbb423b59cb5393c2bb754a7` adds a generation-scoped drain event and keeps established handlers alive after a Mux failure.
- The supervisor closes the old generation's MuxTunnels and streams first, then signals the old generation's handlers to exit.
- Commit `b39da09cb934db5d04a65a4cb1f8547c3b365e96` adds tests for worker-failure isolation and final controller shutdown.
- Hosted preflight [run 52464302556](https://github.com/pirateal/MatrixFlow/actions/runs/52464302556) passed; the updated `tun_mux_overlay_test.py` suite ran 16 tests, including both handler-lifecycle cases.
- The first ingress-restart attempt [run 52463287073](https://github.com/pirateal/MatrixFlow/actions/runs/52463287073) was cancelled by a subsequent branch update before its relay-drop phase; it is not a relay-failover result.
- Replacement qualifications [run 52464302657](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657) and [run 52464322283](https://github.com/pirateal/MatrixFlow/actions/runs/52464322283) use the corrected handler lifecycle. They are in progress; no Cloudflare ingress process-restart pass is claimed yet.

Handler-lifecycle regression check:
- [Standard four-worker overlay run 52464265215](https://github.com/pirateal/MatrixFlow/actions/runs/52464265215) passed all six jobs on the handler-lifecycle fix. All four workers authenticated; all 12 directed TCP routes passed with 16,431 bytes and SHA-256 each; the router recorded 648 packets / 428,232 bytes and zero drops.

## Pinggy raw TCP worker-recovery qualification PASSED — 2026-12-29

The corrected hosted [Pinggy qualification run 52464302543](https://github.com/pirateal/MatrixFlow/actions/runs/52464302543) completed successfully: all six jobs passed.

Verified controller log evidence:
- Pinggy allocated `tcp://junwk-9-234-151-114.run.pinggy-free.link:44095`; MatrixFlow used an explicitly permitted `ws://` WebSocket only because its pinned inner TLS remained required.
- All four workers authenticated to overlay generation 1 and completed all 12 directed peer transfers, 16,431 bytes per route with SHA-256 verification. Router: 648 packets / 428,232 bytes; zero drops.
- The deliberate worker-01 disconnect produced a correct failure quorum containing only worker-01 (`relay_wide=false`); the healthy peers were kept alive until controlled generation drain.
- All four workers reauthenticated to generation 2 on the same Pinggy raw TCP endpoint and passed all 12 directed routes again, with SHA-256 verification and zero router drops.
- All four workers emitted `WORKER_ALL_GENERATIONS_COMPLETE` for generation 2, and all six jobs succeeded.

This validates Pinggy as an alternate ephemeral TCP ingress for the tested authenticated MatrixFlow overlay and worker-disconnect recovery. It does **not** yet test Pinggy tunnel-process restart/hostname replacement. Free Pinggy endpoints remain temporary and must not replace the Cloudflare named-tunnel production path.

## Cloudflare ingress-process restart qualification PASSED — 2026-12-29

[Hosted three-generation relay failover run 52464302657](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657) completed successfully: all six jobs passed (preflight, controller, and all four workers). This verifies worker-session recovery and an actual Cloudflare tunnel-process restart in one workflow.

Controller log evidence:
- Initial watchdog endpoint generation 1: `wss://motivation-instant-cars-efficiency.trycloudflare.com/mfrpc`.
- Overlay generation 1: all four workers authenticated, all 12 directed routes passed, 16,431 bytes each with SHA-256 verification. Router: 648 packets / 428,232 bytes; zero drops.
- Injected worker-01 disconnect: `OVERLAY_INGRESS_FAILURE_QUORUM` recorded only `["worker-01"]`, with `relay_wide=false`. The three healthy peer sessions remained connected until the controller deliberately drained the generation. This confirms the handler-lifecycle correction prevents a single worker fault from being misclassified as a relay outage.
- Overlay generation 2: all four workers reauthenticated and all 12 directed routes passed. Router: 652 packets / 431,160 bytes; zero drops.
- Watchdog emitted `INGRESS_TEST_INJECT_DROP`, killed the original Cloudflare process (exit -9), restarted its supervisor, and published a **different endpoint** as ingress generation 2: `wss://promote-villages-soc-arthritis.trycloudflare.com/mfrpc`.
- The four established worker transport failures were independently observed: `OVERLAY_INGRESS_FAILURE_QUORUM` listed worker-01, worker-02, worker-03 and worker-04, with `relay_wide=true`.
- Controller drained overlay generation 2, reformed overlay generation 3 with a fresh epoch, selected Cloudflare ingress generation 2 and published the new rendezvous against the replacement hostname.
- All four workers authenticated to overlay generation 3; all 12 directed routes passed again, 16,431 bytes each with SHA-256 verification. Router: 650 packets / 429,696 bytes; zero drops.
- All four workers emitted `WORKER_ALL_GENERATIONS_COMPLETE` for generation 3 and all six GitHub Actions jobs completed successfully.

This proves the current prototype can distinguish a single worker-session fault from a relay-wide outage, restart an ephemeral Cloudflare Quick Tunnel with a changed hostname, publish a fresh rendezvous, reform the secure overlay and restore all four workers' traffic. It is still a hosted test using temporary Cloudflare Quick Tunnels; it does **not** qualify a permanent named production tunnel, external Cloudflare Access policy, controller-process failover, or durable in-flight task replay.

Implementation references:
- `3fae037bc813fe6b42f985621a5e1f61e4ee7b0e` — ingress watchdog for Cloudflare/Pinggy.
- `17e60e758347132c25bb5a575797c601680aa168` — watchdog endpoint/state tests.
- `1b74a1307ceabb2a510833d9a5bf46ee22dec129` — controller consumes supervised ingress state and counts the relay-wide failure quorum.
- `ee582b6f7381e62fdbb423b59cb5393c2bb754a7` — keep healthy worker handlers open until generation drain completes.
- `b39da09cb934db5d04a65a4cb1f8547c3b365e96` — handler-lifecycle isolation tests.
- `206fc883e46fc324d8dedd35ffe26460cbe32a8a` — unique run-scoped concurrency group for ingress failover tests.

## Four-runner Slurm compute over secure overlay PASSED — 2026-12-29

[Hosted diagnostic/benchmark run 52465352418](https://github.com/pirateal/MatrixFlow/actions/runs/52465352418) completed successfully with all six jobs: preflight, controller and four workers.

The diagnostic evidence confirms:
- All four runners had the expected fixed TUN addresses (`10.239.0.11` through `10.239.0.14`) and valid routes to worker-01.
- Each worker could establish a TCP connection to worker-01 on Slurm controller port 6817 through the overlay (`TCP_6817_CONNECT_PASS`).
- Slurm reported all four nodes `IDLE` within the registration window; the controller saw worker-01, worker-02, worker-03 and worker-04.
- MUNGE and slurmd were active on all workers; slurmd listened on TCP 6818.
- All four workers reported four logical CPUs.
- The C++ benchmark ran four independent 3-billion-iteration segments (12 billion iterations total) in serial, one-node/four-task and four-node/four-task modes. All four segment checksums matched in every mode:
  - Segment 0: `aeb181a2bd0e9c15`
  - Segment 1: `77dffd6591e2edab`
  - Segment 2: `44c1945b184d7706`
  - Segment 3: `5614a2ea377f43d1`
- All four workers emitted `SLURM_OVERLAY_WORKER_PASS`; worker-01 reported `MATRIXFLOW_SLURM_BENCHMARK_PASS`; the controller received and acknowledged the completion report.

Measured median compute critical paths:
- Serial one task: 24.170 s.
- One runner, four tasks: 6.396 s.
- Four runners, four tasks: 9.161 s.

Measured median `srun` wall times:
- Serial: 41.879 s.
- One runner, four tasks: 6.492 s.
- Four runners, four tasks: 11.642 s.

Thus four runners were 2.638× faster than serial compute, but only 0.698× the speed of one runner with four tasks; full distributed job wall time was about 1.79× slower than the one-node parallel run. The four-node run is a correctness and connectivity success, not yet a performance win over local parallelism. The per-node result also shows one slower task becoming the distributed critical path. Larger work per tile, balanced partitioning and reduced orchestration overhead are required before claiming a speedup over local shared-memory compute.

The registration failure in [run 52464302567](https://github.com/pirateal/MatrixFlow/actions/runs/52464302567) was reproducible only intermittently. The new diagnostic run exposed an ordering hazard: Ubuntu's package installation starts the default slurmd service before the generated cluster configuration is installed, producing an initial DNS-SRV/configuration failure. The later explicit restart uses the right configuration; remote TCP 6817 checks and all four registrations then succeed. It also showed non-fatal PMIx plugin warnings while the pilot is configured with `MpiDefault=none`; the benchmark does not use MPI.

A more deterministic readiness barrier has now been implemented:
- Commit `1863c90b2c1604477a980d91ca4e56ba93d843b9`: worker-02/03/04 wait for worker-01 to report `controller_ready` before restarting slurmd, instead of racing the controller startup.
- Commit `272345ed0d198a07750fabbab3b9a39f377288f9`: tests for the readiness-state gate.
- Commit `91b13aad4cd61b20621f0d0ef7fe5c3c3235be04`: keep only the latest Slurm qualification per branch to avoid runner-capacity starvation.
- New barrier qualification [run 52467026558](https://github.com/pirateal/MatrixFlow/actions/runs/52467026558) is queued/running; do not claim the barrier fix hosted-passed until this run's six jobs and benchmark checksums are verified.



## Recovery qualification PASSED — 2026-12-29 06:02 UTC

The corrected hosted recovery qualification [run 52460396535](https://github.com/pirateal/MatrixFlow/actions/runs/52460396535) completed successfully. All six jobs passed: preflight, controller, and four independent workers.

Verified controller log evidence:
- All four workers authenticated to generation 1.
- `OVERLAY_IPV4_ALL_TO_ALL_PASS` for generation 1: all 12 directed transfers passed, each 16,431 bytes with SHA-256.
- Router totals for generation 1: 648 packets, 428,232 bytes; zero drops at every worker.
- Worker-01 emitted `RECOVERY_TEST_INJECT_DISCONNECT` for generation 1.
- Controller emitted `OVERLAY_GENERATION_DEGRADED` for worker-01 and `OVERLAY_RECOVERY_DRAIN_START`.
- Controller published generation 2 with a fresh epoch, then all four workers authenticated again and `ALL_FOUR_TUN_LINKS_READY generation=2` was logged.
- `OVERLAY_IPV4_ALL_TO_ALL_PASS` for generation 2: all 12 directed transfers passed again, each 16,431 bytes with the same expected SHA-256 values as generation 1.
- Router totals for generation 2: 648 packets, 428,232 bytes; zero drops at every worker.
- Each worker emitted `WORKER_ALL_GENERATIONS_COMPLETE` at generation 2 and its hosted job completed successfully.

The fault-injection fix is therefore hosted-validated: worker-01 continues pumping inbound TUN packets during the delay, and echo-server teardown permits generation rejoin without address-in-use failure.

Companion hosted validations from the same fix commit:
- [Standard four-worker overlay run 52460396511](https://github.com/pirateal/MatrixFlow/actions/runs/52460396511) passed all six jobs. Generation 1 completed 12 directed transfers of 16,431 bytes each; router totals 650 packets / 429,696 bytes, zero drops.
- [Two-worker bidirectional run 52460396551](https://github.com/pirateal/MatrixFlow/actions/runs/52460396551) passed all four jobs. Both independently initiated directions transferred 262,180 bytes and passed SHA-256 verification.

**Status correction:** automatic four-worker generation recovery is now implemented, locally tested, and hosted-tested. It is not yet production-deployed or exposed through a named Cloudflare Tunnel. This milestone proves recovery from the injected worker-session disconnect under the tested controller-relay topology; it does not yet prove controller-process failover, durable task/message replay, relay outage recovery, or production external ingress.

## Recovery qualification update — 2026-12-29 05:57 UTC

The first recovery qualification after the worker-generation accounting fix, [run 52459231206](https://github.com/pirateal/MatrixFlow/actions/runs/52459231206), failed. Its logs now establish the concrete test-harness defects:
- Worker-02 and worker-04 timed out reaching worker-01 because worker-01's injected 180-second disconnect delay used a blocking sleep after reporting. During that sleep it stopped pumping inbound TUN packets, so it could not answer peer TCP probes.
- After the controller degraded generation 1 and reformed generation 2, workers could not complete admission because the previous worker session lifecycle was not cleanly released.
- Worker-01's generation-2 retry hit `OSError: [Errno 98] Address already in use`: the TCP echo server's serve_forever thread was not explicitly joined before rebinding the same service port.
- The controller did publish generation 2 with a fresh epoch, but generation 2 did not reach four authenticated workers. Do not count run 52459231206 as a recovery pass.

Fix commit `05153475f1dcbf338e7dee4c94a5566aa121cf91` ("Keep recovery worker forwarding during fault delay"):
- Replaced the fault-injection sleep with a bounded receive/forward loop that keeps TUN RX active until the deliberate disconnect.
- Explicitly joins the echo server thread during teardown, and joins the optional Dual-IC server thread as well, before the worker attempts another generation.

New hosted qualification launched from this fix and final results are recorded in the PASSED section above: recovery run 52460396535, standard overlay run 52460396511, and two-worker bidirectional run 52460396551.

## Current project state

The internal runner network has hosted evidence for a four-runner IPv4 TUN overlay, reciprocal two-runner encrypted service routing, automatic worker-session recovery across Cloudflare and Pinggy ingress, a four-runner Slurm compute workload, two-host direct UDP connectivity, and two-host authenticated QUIC application streams over that direct path (see the qualification entries above). Direct QUIC remains experimental and is not yet the production/default data plane; the authenticated TLS 1.3 WebSocket/MuxTunnel controller relay remains the default and required fallback. Generation/epoch identity is bound into overlay rendezvous and worker authentication. The hosted recovery proof covers worker disconnect and a Cloudflare ingress-process restart under the tested controller-relay topology; it does not prove controller-process failover or durable in-flight task replay.

Recent application regressions must be kept distinct from networking:
- The first four-runner Mandelbrot attempts hit a 262,144-pixel tile quota, which was an application tile-size issue after the secure overlay passed. The corrected four-runner run [52471109657](https://github.com/pirateal/MatrixFlow/actions/runs/52471109657) then completed a full 1024×1024 render: 1,048,576 pixels across four 262,144-pixel tiles, all four hosted workers reported success, and the distributed image SHA-256 `11f5989eaeaf71b6e5f65db7b776bfe3bad7f02aa90a4414f4b4a312aad7ba27` matched the serial reference exactly. Router totals were 648 packets / 428,232 bytes with zero drops. Performance is not yet improved: distributed wall time was 31.185 s versus 7.041 s for the single-runner serial reference (0.226× end-to-end speedup), largely dominated by per-tile payload receive and transport overhead. This is a correctness/distribution pass, not a performance pass.
- The four-runner Slurm run [52467026558](https://github.com/pirateal/MatrixFlow/actions/runs/52467026558) passed the 4-host IPv4 all-to-all network gate (12 routes, 652 packets / 430,067 bytes, zero drops) but failed during Slurm completion: worker-03 and worker-04 did not acknowledge benchmark completion before timeout. Their logs reported Slurmd PMIx plugin/library errors and CPU-topology configuration mismatches. This is a Slurm runtime/configuration issue after network connectivity was established, not evidence that the TUN overlay failed.

Cloudflare production exposure remains deferred. Direct UDP and authenticated QUIC application streams are qualified for the tested x64/ARM64 pair only. Direct QUIC has not been integrated as an automatic relay upgrade/failback path, and a four-worker direct-UDP/QUIC mesh, full ICE/TURN, controller-process failover, and durable in-flight task replay remain unqualified.

## Verified achievements

### A. Four independent GitHub-hosted runners: full directed IPv4 overlay

- Workflow: [run 52453152055](https://github.com/pirateal/MatrixFlow/actions/runs/52453152055)
- Result: all six jobs passed (preflight, controller, and four worker jobs).
- Four distinct hosted worker jobs authenticated and became ready.
- Every worker successfully tested all other three workers: **12 directed transfers**.
- Every transfer carried **16,431 bytes** and recorded a SHA-256 digest.
- Router aggregate: **650 packets, 429,696 bytes, zero dropped packets**.
- Worker startup was deliberately staggered (15s, 30s, 0s, 45s); early workers continued forwarding for later workers.
- Controller completed four MuxTunnel SHUTDOWN/ACK handshakes; logs showed four MUX_SHUTDOWN_ACK_WAIT received results.
- This is a controller-relayed TUN IPv4 overlay between four independent runner VMs. It is not a direct physical worker-to-worker full mesh.

### B. Two independent hosted workers: reciprocal service routing

- Workflow: [run 52453152051](https://github.com/pirateal/MatrixFlow/actions/runs/52453152051)
- Result: all four jobs passed (preflight, controller, and two worker jobs).
- worker-01 independently opened a route to worker-02; worker-02 independently opened a separate route to worker-01.
- Both directions transferred **262,180 response bytes** and passed SHA-256 verification.
- The two directions were reported separately; this proves independent reciprocal stream initiation, not merely a response on one existing stream.

### C. Secure network preflight and generation primitive

- Workflow: [run 52453167309](https://github.com/pirateal/MatrixFlow/actions/runs/52453167309)
- Result: passed.
- Generation fence tests passed:
  - formation and readiness;
  - reject stale, unknown, and duplicate sessions;
  - release failed pre-READY admission for retry;
  - full reformation invalidates old epoch;
  - old generation cannot degrade a new generation;
  - invalid transitions fail closed.
- Slurm overlay port-policy and parser tests passed.

### D. MuxTunnel lifecycle tests

- Two-worker and four-worker preflight logs include:
  - TCP_MUX_GRACEFUL_SHUTDOWN_PASS;
  - TCP_MUX_UNEXPECTED_DISCONNECT_CALLBACK_PASS;
  - TCP_MUX_CONCURRENT_STREAMS_PASS.
- MuxTunnel accepts an optional one-shot on_failure callback. Unexpected read/protocol EOF and heartbeat send failure notify it. Graceful shutdown does not notify it.
- The controller-side secure overlay binds each MuxTunnel callback to the worker ID and captured generation/epoch. The generation fence only degrades the currently matching READY generation, so an old callback cannot degrade a later generation.
- The tests prove local mux callback semantics. They do not yet prove hosted fault injection or end-to-end automatic recovery.

## Recovery implementation history (superseded by the verified qualification above)

The following entries preserve historical implementation details and failed qualification attempts. The recovery feature is now hosted-validated as recorded at the top of this ledger. Do not reimplement it:
- `3a66bb0dda341959f7b961fcf6474d054bf7961d` — controller drain and fresh-generation rebuild primitive.
- `cf457028a1b4cd18c44b41de270cdbb29f642339` — bounded worker generation rejoin loop and fault injection.
- `57a4f44e23ecf9c68a22106b43afc8cbdfe93c88` — controller supervisor drain, rendezvous republish and reformation.
- `238dedb17ed1b27d0d3ec44f51f302474ce4fd08` — expected fault injection enters recovery path.
- `96f892d4e677a5c32e064a17568d158c0e7da698` — workers select newest generation rendezvous.
- `5e1b4900c13225f4b0c085a94bbd1380ea1fefd4` — generation-scoped failure wakeups.
- `6130f56c5404bb5c1d9df389594856aa910655eb` — delay fault injection until peer reports settle.
- `dcda34b5067c094b740cb1e06c844645ff1e51f7` — hosted four-worker recovery fault-injection workflow.
- `20e736c26116fc3d627a64f27c9941c1d97597e2` — push qualification enabled for recovery workflow.

Hosted tests currently in progress:
- [Automatic recovery qualification run 52457003341](https://github.com/pirateal/MatrixFlow/actions/runs/52457003341): preflight passed, but worker-02 and worker-04 failed generation-1 TCP probes to worker-01 before the full report set was collected. Logs show `TimeoutError: worker-02/04 could not reach worker-01`; the fixed 70s post-report disconnect timer overlapped the staggered probe window. Controller and remaining workers were still running at the last poll; do not count this as a recovery result.
- Workflow correction commit `b418e3c3be29590cb8346ddc2e253ce92774481e` increases the injected disconnect delay to 180s to let all staggered generation-1 probes finish before the fault. [Corrected qualification run 52457632057](https://github.com/pirateal/MatrixFlow/actions/runs/52457632057) is queued.
- [Four-worker overlay run 52456967454](https://github.com/pirateal/MatrixFlow/actions/runs/52456967454): preflight passed; controller plus four worker jobs running.
- [Two-worker bidirectional run 52456967436](https://github.com/pirateal/MatrixFlow/actions/runs/52456967436): passed all four jobs. Both independent directions transferred 262,180 bytes with SHA-256 verification. Controller DNS became ready on attempt 3, with two addresses returned using system DNS or HTTPS DoH.

Do not mark failover achieved until run 52457003341 shows generation 1 traffic, injected disconnect, DEGRADED/DRAIN/REFORM and generation 2 rendezvous, all four workers rejoining, and all 12 generation-2 transfers passing. The recovery implementation is now present; this is a test/qualification task, not a greenfield implementation task.

## Important implementation map

| File | Responsibility |
|---|---|
| experiments/network_node/tcp_mux.py | Framed multiplexing, heartbeat, graceful SHUTDOWN/ACK, one-shot unexpected-failure callback |
| experiments/network_node/tcp_mux_test.py | Concurrent stream, graceful shutdown, unexpected disconnect callback tests |
| experiments/network_node/tun_mux_overlay.py | Four-worker TUN overlay, controller admission, generation-bound stream OPEN, controller failure fencing |
| experiments/network_node/overlay_generation.py | Thread-safe generation/epoch fence and state transitions |
| experiments/network_node/overlay_generation_test.py | Generation admission, stale identity, release, and reformation tests |
| experiments/network_node/reverse_tcp_bridge.py | Run-scoped rendezvous publishing/lookup; compatibility epoch for legacy callers |
| experiments/network_node/OVERLAY_RECOVERY_PROTOCOL.md | Recovery state machine and acceptance contract |
| docs/networking/INTERNAL_RUNNER_NETWORK_SECURITY.md | Overall topology, threat boundaries, routing policy, Cloudflare restrictions |

## Important fixes already made — do not redo without evidence

1. **Rendezvous epoch compatibility:** legacy reverse-TCP callers do not pass an epoch. publish_rendezvous now generates a random 128-bit epoch when omitted, while validating explicit epochs. Commit f463a4bcd6af820c5a0706adef5b6ce4bebaf238.
2. **Generation-bound initial handshake:** rendezvous generation/epoch are echoed in the controller challenge and authenticated worker hello; exact worker admission and stream OPEN are fenced. See branch history and OVERLAY_RECOVERY_PROTOCOL.md.
3. **MuxTunnel unexpected failure callback:** commit b757a06d9ac44ba823e3d12e9d75819b5743d6fc.
4. **Controller generation degradation integration:** commit 572d87d3d21873684d123158a1f0fe2fe2d50cc3, syntax correction a55a597d11d5658295c2cd98dbd8b2e4bdd1b3e8.
5. **Regression test for unexpected disconnect callback:** commit 704be13116729fa12b8a92db431b3bc3f60c3176.
6. **Recovery boundary documented:** commit 2bbdb98054a3efe3231b0c9943818c4c1a57d0ee.

Do not assume an older run's cancellation or failure invalidates a later passing run. Use the run IDs above as the current verified baseline and check the current branch before changing these components.

## Remaining work — exact next milestone

### E. Implement coordinated generation recovery

The required acceptance test is:

1. Start controller and four independent worker jobs; authenticate generation 1 and record its epoch.
2. Confirm all 12 directed transfers pass in generation 1.
3. Deliberately terminate one established worker session after READY.
4. Verify controller logs one OVERLAY_GENERATION_DEGRADED event for generation 1, with the failed worker and reason.
5. Fence every old-generation OPEN and callback; do not allow partial mixing of old and new worker links.
6. Drain and close every old MuxTunnel, stream, TUN link, router queue, and generation-scoped report/event.
7. Transition DEGRADED → DRAINING → FORMING; increment generation to 2 and generate a fresh unpredictable 128-bit epoch.
8. Republish the run-scoped rendezvous with generation 2 and the new epoch.
9. All four worker processes—not only the failed worker—must rediscover rendezvous, authenticate again, and rebuild their MuxTunnel/TUN links against generation 2.
10. Reject a replay of the generation-1 epoch/proof and any stale generation-1 OPEN.
11. Repeat all 12 directed transfers in generation 2 with byte counts and SHA-256 checks.
12. Capture a hosted GitHub Actions run proving the full sequence. Only then mark automatic recovery as achieved.

### Required design safeguards

- Make recovery a single-owner controller state machine; do not let multiple Mux callbacks independently rebuild the network.
- Use a bounded recovery attempt/deadline and explicit terminal failure. Never silently retry forever.
- Ensure each worker has a persistent supervisor loop with backoff and rendezvous refresh; preserve the existing worker identity and fixed virtual IP.
- A new generation must get a fresh epoch and fresh router/mux/TUN state. Never reuse stream IDs or pending route state across generations.
- Ensure report IDs and readiness events are generation-scoped.
- A lost worker invalidates the entire four-worker generation for the first implementation. Reconnect all four before routing traffic again.
- Keep graceful shutdown separate from unexpected failure handling.
- Add tests for duplicate failure notifications, simultaneous worker losses, late stale callbacks, stale rendezvous, controller interruption, recovery timeout, and failure during recovery.
- Keep the internal controller-relay topology as fallback. Do not add public ingress or arbitrary proxy routes.

### F. After recovery is proven

1. Run Slurm/CPU workload traffic through the recovered generation.
2. Add controller restart/failover tests and durable task/message recovery.
3. Only after internal recovery passes, configure a named Cloudflare Tunnel and narrow Access policy. Keep inner TLS pinning and run-scoped worker authentication.
4. Update this ledger with run links, exact transfer totals, digests, failure injections, and limitations.

## Rules for future work

- Read this ledger and experiments/network_node/OVERLAY_RECOVERY_PROTOCOL.md before editing networking.
- Treat the hosted run evidence as the source of truth; local tests are necessary but not sufficient.
- After each change, run preflight first, then two-worker transport if shared mux/bridge code changed, then four-worker overlay if TUN/controller/generation code changed.
- Do not cancel a healthy long-running hosted qualification unless a concrete blocking defect is identified.
- Record commit SHA, workflow run ID, job conclusions, and actual log evidence here after each milestone.
- Clearly distinguish implemented, locally tested, hosted-tested, and production-deployed features.

## 2026-12-29 qualification orchestration update

- Commit `2123cab8ad99f15a80e9a9e01ee5fafca88ba3b8` changes the four-worker automatic-recovery workflow concurrency policy to `cancel-in-progress: true`. A newer qualification now supersedes a stale run in the same concurrency group.
- The earlier stuck recovery attempt `52457003341` was subsequently cancelled by GitHub; it is not evidence of an overlay or recovery pass.
- Corrected recovery qualification run `52457875654` is the active hosted attempt. Its preflight passed and controller plus all four worker jobs started. At ledger update time the end-to-end jobs were still running; no generation-2 recovery result is claimed yet.
- The corrected fault-injection delay is 180 seconds (`b418e3c3be29590cb8346ddc2e253ce92774481e`) so the staggered peer probes can settle before worker-01 disconnects.
- Next evidence to record: generation-1 all-to-all report, injected disconnect, DEGRADED/DRAIN/REFORM, generation-2 epoch, all four worker re-authentications, and 12 successful generation-2 directed transfers with hashes and router counters.

## 2026-12-29 four-runner Mandelbrot qualification — passed

- Source revision: `907363280dcf70f449cc2405a05986179e9db042`.
- Hosted workflow: [run 52470302001](https://github.com/pirateal/MatrixFlow/actions/runs/52470302001) — completed successfully; preflight, controller, and all four worker jobs passed.
- Workload: 1024 × 1024 grayscale Mandelbrot image, 254 iterations, 1,048,576 total pixels. Four workers each computed one 1024 × 256 tile (262,144 pixels).
- Correctness: assembled image SHA-256 and serial-reference SHA-256 both equal `11f5989eaeaf71b6e5f65db7b776bfe3bad7f02aa90a4414f4b4a312aad7ba27`. Exact pixel equality was checked before completion.
- Artifact: [matrixflow-mandelbrot-52470302001](https://github.com/pirateal/MatrixFlow/actions/runs/52470302001/artifacts/18124105680), PNG grayscale 8-bit, 75,499 bytes.
- Overlay prerequisite in the same run: all 12 directed worker-to-worker probes passed; each transferred 16,431 bytes with SHA-256 verification. Router totals: 648 packets, 428,232 bytes, zero drops.
- Timings: serial reference 8.711346 s; distributed wall time 32.524839 s; aggregate worker compute time 6.899444 s. End-to-end speedup ratio 0.268× (distributed was slower). Remote tile round trips were 26.86–32.51 s, so network/transport overhead dominates this hosted workload. Do not describe this as a performance speedup.
- Root cause of the preceding quota failure: serial reference calculation attempted to pass the entire 1024 × 1024 image through the single-tile validator, whose 262,144-pixel limit is intentional. Fix in `e7f1e04f6e0a6405d2e07293ce1f55c934b2573e`: compute the serial reference in quota-bounded chunks without weakening the tile limit. Boundary and chunking tests added in `907363280dcf70f449cc2405a05986179e9db042`; the hosted preflight passed.
- Classification: four-runner execution, routing, tile transport, exact assembly, serial equivalence, and PNG artifact are hosted-tested. The Cloudflare Quick Tunnel remains ephemeral, and this test demonstrates correctness rather than distributed speedup. Next engineering milestone is to profile and reduce remote request/round-trip overhead before scaling the workload.


## Adaptive relay/direct path selector — state machine PASSED, integration pending

Hosted qualification: [run 52474093652](https://github.com/pirateal/MatrixFlow/actions/runs/52474093652) passed on both x64 and ARM64 hosted runners. Both jobs compiled the new selector and completed its deterministic test suite.

Implementation:
- `experiments/network_node/adaptive_transport.py` adds a thread-safe relay-first path selector with states `RELAY_ONLY`, `DIRECT_PROBING`, `DIRECT_ACTIVE`, `RELAY_FALLBACK`, and `RECOVERING`.
- A direct path is selected only after both peer authentication and QUIC handshake completion are reported, while the relay remains healthy.
- Direct-path failure returns selection to the relay; simultaneous relay/direct failure enters `RECOVERING`; relay restoration returns to relay-only.
- Session ID and overlay generation fence every transition, and generation advancement rejects late callbacks from the prior session.
- `experiments/network_node/adaptive_transport_test.py` covers relay-first behaviour, failed authentication, successful upgrade, direct failure, relay failure/recovery, retries, and stale-generation rejection.
- Design and acceptance gates: [`docs/networking/ADAPTIVE_TRANSPORT_DESIGN.md`](ADAPTIVE_TRANSPORT_DESIGN.md).

Important boundary: this is a tested control-plane state machine, **not yet wired into the live TUN/MuxTunnel packet router**. It does not migrate existing streams, replay in-flight tasks, or provide exactly-once execution. The established TLS 1.3 WebSocket/MuxTunnel relay remains the live default. Next gate is a two-peer service-stream manager that retains relay while opening explicitly opted-in new streams over direct QUIC, followed by injected direct/relay failures. Do not claim four-peer direct mesh or transparent failover until separately hosted-tested.

## TLS batching preflight passed; four-runner Mandelbrot ingress regression — 2026-12-29

- Secure network preflight [run 52474713689](https://github.com/pirateal/MatrixFlow/actions/runs/52474713689) passed on commit `e6e51c1bf47a2b9b685ea7b1f9c88bc4b8235f10`. This covers the TLS write-batching change and the secure overlay unit/integration preflight suite.
- Two-worker bidirectional qualification [run 52474713682](https://github.com/pirateal/MatrixFlow/actions/runs/52474713682), automatic recovery [run 52474713722](https://github.com/pirateal/MatrixFlow/actions/runs/52474713722), and four-worker TUN overlay [run 52474713763](https://github.com/pirateal/MatrixFlow/actions/runs/52474713763) completed successfully on the same commit.
- The four-runner Mandelbrot workload [run 52474713717](https://github.com/pirateal/MatrixFlow/actions/runs/52474713717) failed after preflight passed. All four worker jobs created and configured their TUN interfaces and printed `MANDELBROT_TILE_SERVER_READY`, but none completed the authenticated WebSocket handshake. The controller ended with `TimeoutError: generation 1: workers did not authenticate`; workers reported peer closure and Cloudflare WebSocket upgrade rejections including HTTP 530.
- This is an ingress/session-establishment failure, not a Mandelbrot computation or image-hash mismatch: the tile computation did not reach the stage where a result could be measured. Do not infer any performance result from this run.
- The workflow's Cloudflare Quick Tunnel readiness probe currently verifies only TCP reachability to the public hostname, not a successful WebSocket upgrade through to the live MatrixFlow origin. That probe is insufficient as a readiness gate. Next work: add an authenticated, bounded end-to-end ingress health check after the local controller listener is live; preserve the existing pinned TLS and worker HMAC admission; improve retry/backoff for transient 5xx/530 responses; and rerun the four-worker workload. Do not disable certificate pinning or worker identity checks to mask ingress failures.
- Hardware packet-controller work remains a design proposal only; no hardware datapath has been implemented or benchmarked.

## Public ingress health qualification and provider convergence — 2026-12-29

- Commit `f594c962b75471ac0116d78546410fbcc58db79e` adds a real public WebSocket-upgrade probe to `ingress_watchdog.py`. An ingress endpoint is no longer marked ready merely because a tunnel process printed a URL. The watchdog retries `/mfrpc` until it receives a valid WebSocket upgrade from the public edge through to the live origin; failed probes cause bounded tunnel restart. This is a transport/origin health gate, not proof of application TLS or worker authentication.
- Commit `d3c2f69a7ef04c5c1229b35a5fa10dd58cdf1333` adds tests for transient HTTP 530-style probe failures followed by recovery, plus persistent origin failure. The secure ingress failover workflow preflight passed in [run 52477195103](https://github.com/pirateal/MatrixFlow/actions/runs/52477195103), including these tests.
- Commit `3d3a15656f5cf2ff94504ca6f76f25fd5929bd68` removes a readiness-ordering deadlock in the Cloudflare failover workflow: the controller now binds its local origin before the watchdog is expected to prove public WebSocket reachability. Previously the workflow waited for watchdog readiness before starting the origin, which is incompatible with an end-to-end probe.
- The Cloudflare four-worker failover run [52477195103](https://github.com/pirateal/MatrixFlow/actions/runs/52477195103) passed preflight; its hosted four-worker qualification was still in progress at ledger update time. Do not count this as a full Cloudflare success until all workers authenticate, the directed overlay probes pass, the injected ingress interruption reforms a new generation, and all workers rejoin.
- Pinggy failure analysis: in [run 52474713725](https://github.com/pirateal/MatrixFlow/actions/runs/52474713725), the controller runner did not publish rendezvous until about five minutes after worker-01 began. Worker-01's 240-second rendezvous/recovery deadline expired before the controller became available; the other three workers authenticated. This was runner scheduling skew, not evidence that Pinggy TCP forwarding itself was unusable.
- Commit `237ddfee7952e5bbdeee05ae018f21be88b51689` moves Pinggy onto the same ingress watchdog and public WebSocket health gate as Cloudflare. Commit `82527554aae3744e1561be468cd91f16f3259834` increases Pinggy worker rendezvous and recovery waits to accommodate independent GitHub runner startup skew. The updated Pinggy workflow still requires a hosted run before its behavior can be claimed as validated.
- Security boundary retained: Pinggy uses raw TCP + WebSocket transport only; pinned MatrixFlow TLS and per-run worker HMAC remain mandatory inside the tunnel. Cloudflare uses WSS at the edge plus pinned inner MatrixFlow TLS. A public WebSocket 101 is only the transport-health layer.
- Capability qualification ladder: (1) DNS/TCP reachability; (2) public WebSocket 101 to the origin; (3) pinned inner TLS certificate match; (4) per-run GitHub job identity + HMAC admission; (5) bidirectional routed packet delivery; (6) multi-worker all-to-all reachability; (7) tunnel loss, restart, new generation and worker rejoin; (8) sustained payload/latency/loss measurements; (9) provider failover while preserving generation fencing and queue correctness. A pass at one layer must not be reported as proof of later layers.

### Ingress probe strengthened to pinned inner TLS

- Commit `151797d4f2419192854a6ac639b5d2c4e3fc23c3` extends the public ingress readiness probe beyond WebSocket 101: when given the controller certificate, it now completes a TLS 1.3 handshake over the public tunnel and checks the exact certificate SHA-256 pin.
- Commits `53444dbba13b42a55f73eb08cbecab712701ead5`, `10c88cce9b474e75a3403928f60c14eb8b8eddf5`, and `380a49301cf2e38b93eb84960bdfe18f3f64975d` add malformed-pin validation and configure both Cloudflare and Pinggy workflows to use the same pinned-TLS readiness gate.
- Cloudflare and Pinggy workflows now start the controller origin before ingress readiness is awaited. Worker rendezvous/recovery timeouts are extended to tolerate independently queued GitHub-hosted runners; Pinggy's prior worker-01 failure was traced to its deadline expiring before controller startup.
- These latest pinned-TLS changes are committed but still require their own hosted preflight and full integration run. The earlier preflight pass in run 52477195103 predates the pinned-TLS extension and must not be cited as validating it.

### Hosted preflight results for the pinned-TLS ingress gate

- Cloudflare failover workflow [run 52477599023](https://github.com/pirateal/MatrixFlow/actions/runs/52477599023) — preflight passed on `0f91345809c9fb3e989839de59dfeb5caf145f71`. This includes compilation and the new real local WebSocket + pinned TLS integration test. The five hosted controller/worker jobs were queued at the time of this check; full Cloudflare qualification is pending.
- Pinggy recovery workflow [run 52477608094](https://github.com/pirateal/MatrixFlow/actions/runs/52477608094) — preflight passed on `da3d240b7c68e3d9db9a077fc64cf3a8b52d65e4`, including the same ingress TLS integration test. Its hosted controller/worker jobs were queued at the time of this check; full Pinggy qualification is pending.
- The prior Cloudflare run [52477195103](https://github.com/pirateal/MatrixFlow/actions/runs/52477195103), on the earlier WebSocket-only health gate, published its run-scoped Cloudflare rendezvous after the origin became reachable. It is not a validation of the later pinned-inner-TLS probe.

## Cross-provider ingress failover implementation — 2026-12-29

- Commit `209db764b1bb998547b00583ffc4140d2971297d` adds continuous public ingress health checks: the watchdog periodically probes WebSocket upgrade and pinned inner TLS, and restarts an ingress process if the public route stops reaching the controller.
- Commit `6d03e501efe060bb7e8a532f743555ee72acc4e0` adds a bounded one-time provider fallback selector; `301e189faad525cab1feb2f62caeda898703c35c` tests fallback selection and prohibits loops back to the same or already-failed provider.
- Cloudflare qualification is configured to start on Quick Tunnel and fail over to Pinggy TCP after the injected outage/restart limit. Workers allow either WSS or WS transport, but still require the exact per-run TLS certificate fingerprint and GitHub/HMAC worker authentication.
- Pinggy qualification is configured for the reverse direction: Pinggy TCP first, then Cloudflare Quick Tunnel fallback. Both paths use the same public WebSocket + pinned inner TLS readiness gate, generation-fenced rendezvous, and existing routed IPv4 overlay.
- The qualification scenarios intentionally combine a worker disconnect/rejoin and an ingress-provider transition, so the controller must form three generations and prove all four workers can rejoin through the alternate provider. A provider change is counted only after the replacement endpoint completes the pinned TLS probe and a new generation rendezvous is published.
- The workflows are now serialized by branch so successive commits do not create a large backlog of redundant multi-runner qualifications. The newest Cloudflare and Pinggy cross-provider tests are pending hosted execution; do not claim automatic provider failover as proven until the workflow logs show both provider names, generation transitions, four authenticated workers, and all directed probes passing.

### Bidirectional provider failover qualification wiring

- Commit `6d03e501efe060bb7e8a532f743555ee72acc4e0` makes one-time fallback selection explicit; `301e189faad525cab1feb2f62caeda898703c35c` adds unit assertions for primary/fallback direction and prevents repeat or same-provider fallback.
- Commit `84ef8b14b2d73492efb1d4839839ce5aa7126e50` configures Cloudflare → Pinggy failover, periodic pinned-TLS health checks, and an injected provider outage. Commit `a136dc62e7be60248426930401f228af74b29c21` allows workers to accept the alternate plain-WS transport only with the mandatory inner TLS pin.
- Commits `697e5ca9dfed144ce6e10bc96bd4165b4aed6b26` and `c8d2a7950d282445c57e81d6239dd582a22b1128` configure the reverse Pinggy → Cloudflare scenario, including the same pinned-TLS checks and three-generation recovery.
- Commit `c780b6195b3b07f9550c6f0806872fab7741c246` serializes Cloudflare qualification runs by branch so the latest qualification supersedes stale queued revisions.
- The new cross-provider runs are [Cloudflare workflow 52478123007](https://github.com/pirateal/MatrixFlow/actions/runs/52478123007) and [Pinggy workflow 52478089883](https://github.com/pirateal/MatrixFlow/actions/runs/52478089883). Both were queued at this ledger update. Earlier pinned-TLS preflight passes remain valid for the ingress probe, but the new continuous-monitoring and provider-switch logic still needs its own preflight and full hosted pass.


## Four-runner 8K Mandelbrot and Cloudflare-to-Pinggy recovery passed — 2026-12-29

- Four-runner distributed Mandelbrot workflow [run 52503307409](https://github.com/pirateal/MatrixFlow/actions/runs/52503307409) completed successfully: preflight, controller, and all four worker jobs passed. The controller authenticated worker-01 through worker-04, established the IPv4 overlay, passed all 12 directed peer probes, and completed the image through 128 tiles (32 tiles per worker).
- The generated PNG is 7680 × 4320 (33,177,600 pixels), 8-bit grayscale, with 254 maximum iterations. Its decoded pixel SHA-256 is `3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0`, exactly matching the serial reference hash. Artifact ID: `18138586143`; artifact name: `matrixflow-mandelbrot-52503307409`.
- Measured image computation: distributed wall time 216.176927 s versus serial reference 275.949898 s, or 1.277× end-to-end speedup in this hosted run. Aggregate worker compute time was 298.289538 s. Treat this as a measured result for this runner cohort and workload, not a general scaling guarantee. Worker-01's partition was computed locally by the controller-side process; workers 02–04 served the other three partitions over the overlay. All four runner jobs participated, but this is not four remote tile workers.
- Independently downloaded and checked the PNG: dimensions 7680 × 4320, mode L, file SHA-256 `cb9f468b2ec0f59ac61500b4832a514f403b11800c5738e4445ee03e622fcd6a`; decoded pixel hash matches the serial reference above. The file-byte hash and decoded-pixel hash are different measurements and must not be compared to one another.
- Cross-provider recovery qualification [run 52503307349](https://github.com/pirateal/MatrixFlow/actions/runs/52503307349) completed successfully across preflight, controller, and all four workers. Cloudflare Quick Tunnel first passed public WebSocket plus pinned inner TLS. The test then deliberately terminated Cloudflare ingress; the watchdog selected Pinggy, which also passed public WebSocket plus the same pinned inner TLS check.
- The same run exercised three overlay generations: generation 1 on Cloudflare; generation 2 after a deliberate worker disconnect/rejoin; and generation 3 after the ingress interruption and provider switch to Pinggy. All four TUN links became ready in generations 2 and 3, all 12 directed peer routes passed in both generations with 16,431-byte payloads and matching per-route SHA-256 reports, and generation-3 router statistics reported 650 packets with zero drops. This validates the tested Cloudflare → Pinggy failover and rejoin path, not permanent availability of either free tunnel provider.
- A separate standalone four-worker TUN qualification [run 52503307451](https://github.com/pirateal/MatrixFlow/actions/runs/52503307451) failed during its own ingress setup. Keep that failure visible: it does not negate the integrated recovery pass above, but shows that independent Cloudflare tunnel establishment remains intermittent and needs repeat qualification.

## Four-runner dynamic Mandelbrot scheduler qualification PASSED — 2026-12-29

Hosted workflow [run 52507425445](https://github.com/pirateal/MatrixFlow/actions/runs/52507425445) completed successfully with all six jobs: preflight, controller, and worker-01 through worker-04. It used the authenticated Cloudflare WebSocket/MuxTunnel/TUN overlay and dynamic global tile queue.

Workload and integrity:
- 8K grayscale image: 7680 × 4320 = 33,177,600 pixels; maximum iteration count 254; 128 quota-bounded tiles.
- Distributed wall time: **82.229531 s**.
- Serial Python reference time: **154.818526 s**.
- Measured end-to-end speedup: **1.883×** for this runner cohort and workload.
- Pixel SHA-256: `3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0`, exactly equal to the serial reference hash.
- Aggregate reported worker compute time: 196.008219 s; max/min per-worker compute-time ratio: 2.833.
- Artifact ID: `18138926747`; artifact name: `matrixflow-mandelbrot-52507425445`.

Scheduling distribution:
- worker-01: 81 tiles, 20,904,960 pixels, 77.436676 s compute (controller-side local execution).
- worker-02: 15 tiles, 3,916,800 pixels, 40.038356 s compute.
- worker-03: 16 tiles, 4,177,920 pixels, 51.199442 s compute.
- worker-04: 16 tiles, 4,177,920 pixels, 27.333745 s compute.
- All four hosted runner jobs participated, but worker-01 computed its assigned tiles locally; worker-02 through worker-04 served remote tile requests over the overlay.

Interpretation and limitations:
- The run demonstrates successful dynamic task allocation and verified distributed output. The 1.883× speedup is a positive single-run result, not a controlled A/B comparison to static scheduling: the earlier static 8K run used a different runner cohort and its serial reference took 275.949898 s.
- The current dynamic policy is not yet balanced by compute share: the local controller runner received 81/128 tiles, while each remote runner received 15–16. The scheduler is currently replenishing the slot that finishes first, without measuring and compensating for local-vs-network task cost.
- Remote request measurements show substantial accumulated connection and response-header wait. These are sums across overlapping RPCs, not critical-path wall time. They justify investigating persistent tile connections, lower per-tile RPC overhead, and concurrency before claiming network saturation or linear scaling.
- Keep the preceding static run [52503307409](https://github.com/pirateal/MatrixFlow/actions/runs/52503307409) as the historical baseline. Do not claim the dynamic run's speedup delta as a controlled scheduler-only improvement.
- Next performance qualification: compare Python scalar tiles against a portable native C kernel on the same runner cohort, verify byte-for-byte equality against the Python reference, and measure one-, two-, and four-slot execution per runner. Keep the secure transport and serial verification enabled.

## Four-runner persistent tile RPC qualification PASSED — 2026-12-29

Hosted workflow [run 52510103025](https://github.com/pirateal/MatrixFlow/actions/runs/52510103025) completed successfully with all six jobs (preflight, controller, and four workers). The benchmark used the dynamic global tile scheduler and persistent TCP sessions over the authenticated Cloudflare WebSocket/MuxTunnel/TUN overlay.

Workload and integrity:
- 7680 × 4320 grayscale image (33,177,600 pixels), 254 maximum iterations, 128 tiles.
- Distributed wall time: **61.729022 s**; serial Python reference: **146.782399 s**; reported end-to-end speedup: **2.378×** for this hosted cohort.
- Pixel SHA-256: `3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0`, exactly matching the serial reference.
- Aggregate worker compute time: 195.870975 s; max/min per-worker compute-time ratio: 1.489.
- Worker distribution: worker-01 68 tiles / 17,510,400 pixels; worker-02 17 / 4,439,040; worker-03 21 / 5,483,520; worker-04 22 / 5,744,640. Worker-01 computed locally; workers 02–04 served RPC tiles.
- Artifact ID: `18139747633`; artifact name: `matrixflow-mandelbrot-52510103025`.

Persistent connection measurements:
- Sum of remote `connect_seconds`: **10.373173 s** (worker-02 4.915941 s, worker-03 4.817962 s, worker-04 0.639270 s).
- The prior dynamic run without persistent sessions [52507425445](https://github.com/pirateal/MatrixFlow/actions/runs/52507425445) accumulated **163.488812 s** of remote connect time (54.928000 + 51.424587 + 57.136225 s). This is a 93.7% reduction in the sum of connection-setup timings across tile requests.
- The wall times (82.229531 s vs 61.729022 s) and speedups (1.883× vs 2.378×) are promising but are separate runner cohorts, not a controlled A/B comparison. Do not claim the entire wall-time difference was caused by persistent sessions.
- Per-request `response_header_seconds` includes remote tile computation plus response/transport/queueing time; it is not a pure network-latency metric. Keep remote compute time, connection setup, payload receive and response wait distinct in analysis.

Next experiment: portable native C11 Mandelbrot kernel invoked through ctypes (which releases the Python GIL during the C call), with the existing Python scalar implementation retained as the byte-exact serial reference. Compare one, two and four compute slots per runner while keeping transport and SHA-256 checks enabled.


## Native C11 8K Mandelbrot run PASSED with verified pixels — 2026-12-29

Hosted workflow [run 52511553446, attempt 2](https://github.com/pirateal/MatrixFlow/actions/runs/52511553446) completed successfully. The first attempt failed before compute because the temporary Cloudflare ingress returned HTTP 530; the failed jobs were retried, and the second attempt passed all six jobs (preflight, controller, and four workers).

Native backend and network qualification:
- All four Ubuntu 24.04 x86-64 workers compiled and loaded the C11 native kernel (MATRIXFLOW_NATIVE_KERNEL_READY). Reported compile times: worker-01 2.240697 s, worker-02 0.258749 s, worker-03 0.189724 s, worker-04 0.620019 s.
- The authenticated four-node IPv4 overlay completed all 12 directed peer probes. Each route transferred 16,431 bytes with matching SHA-256; router counters reported 652 packets and zero drops.
- The production workload ran with native backend, dynamic scheduling, and four configured slots on each worker. Image: 7680 × 4320, 33,177,600 pixels, 8-bit grayscale, max_iter 254, 128 tiles.
- Distributed wall time: **7.406100 s**. Serial Python reference time: **154.347479 s**. Reported end-to-end ratio versus that Python reference: **20.841×**. Aggregate worker compute time: **4.792220 s**; throughput over wall time: **4,479,766.9 pixels/s**.
- Image pixel SHA-256: 3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0; reference SHA-256 is exactly the same. The artifact was independently extracted and checked: 7680 × 4320, mode L, PNG, 1,293,722 bytes; file SHA-256 cb9f468b2ec0f59ac61500b4832a514f403b11800c5738e4445ee03e622fcd6a. Artifact ID: 18141448626; name: matrixflow-mandelbrot-52511553446.

Important scheduling qualification:
- This result proves the native C11 path, output integrity, and four-worker overlay connectivity. It does **not** prove four-node compute scaling. The scheduler assigned worker-01 116/128 tiles (30,044,160 pixels, about 90.6%); workers 02, 03, and 04 each received only four tiles (1,044,480 pixels each).
- The three remote workers opened four RPC connections each and reused none (new_connections=4, reused_connections=0). Worker-01 accounted for 4.769537 s of the 4.792220 s aggregate worker compute time.
- Code inspection explains the skew: the dynamic scheduler initially fills each node's slots, then replenishes the slot belonging to whichever node finishes. The local C calls completed before the remote RPCs returned, so worker-01 repeatedly took work from the shared iterator and exhausted it before remote slots could be replenished. This is a scheduling/fairness and per-tile RPC latency issue; the TUN route tests passed.
- The 20.841× metric is against the Python serial reference and must not be described as a four-node speedup or a native-vs-native A/B result. The native 8K output is verified, but a controlled native single-node versus multi-node benchmark and a fair-share scheduler remain outstanding.

Next performance work:
- Add a scheduling policy that prevents the local worker from draining the global queue while remote slots are still completing their first assignments, and record per-node work shares and per-slot connection reuse.
- Benchmark native one-node and multi-node execution on the same runner cohort. Keep the Python scalar byte-exact reference, SHA verification, and secure overlay tests enabled. Do not claim linear or four-node scaling until the work share and timing demonstrate it.


## Batched four-worker native 8K Mandelbrot — equal partition PASSED; throughput issue isolated — 2026-12-29

Hosted workflow [run 52515903736](https://github.com/pirateal/MatrixFlow/actions/runs/52515903736) completed successfully with all six jobs. The new implementation introduced pipelined tile batches (four tiles per TCP write) over per-thread persistent tile sockets and switched the 8K qualification to equal initial static partitions.

- Workload: 7680 × 4320, 33,177,600 grayscale pixels, max_iter 254, 128 tiles, native C11.
- Every worker received 32 tiles and 8,294,400 pixels. This removed the previous local queue-drain skew.
- Distributed wall time: **82.690889 s**; serial Python reference: **278.466240 s**; reported ratio: **3.368× versus Python**. Aggregate native worker compute time: **3.972254 s**.
- Each remote worker used 8 batched RPC calls to deliver 32 tiles; four connections were opened and four reused. Compressed data sent: worker-02 524,635 bytes, worker-03 524,310 bytes, worker-04 298,704 bytes. Pixel SHA-256 exactly matched the Python reference: `3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0`.
- The equal pixel split did not equalize Mandelbrot work: max/min aggregate worker compute-time ratio was 12.45 because contiguous vertical bands contain different iteration complexity.
- Artifact ID: `18142651877`; name: `matrixflow-mandelbrot-52515903736`. Independently extracted and checked: PNG 7680 × 4320, mode L, 1,293,722 bytes; file SHA-256 `cb9f468b2ec0f59ac61500b4832a514f403b11800c5738e4445ee03e622fcd6a`.

## Interleaved native 8K Mandelbrot and native serial baseline — PASS, overlay transport is bottleneck — 2026-12-29

Hosted workflow [run 52518999306](https://github.com/pirateal/MatrixFlow/actions/runs/52518999306) completed successfully with all six jobs on commit `aaa868348a5c4bb4782f33219b3e1b6a0552d5b2`. The static partition now round-robins 34-row tiles across workers so each runner processes a representative mixture of the image's high- and low-iteration regions. The run also computes both Python and native serial references and requires both pixel buffers and SHA-256 digests to match the distributed result.

Workload and integrity:
- 7680 × 4320, 33,177,600 pixels, max_iter 254, 128 tiles, native C11 on all four Ubuntu 24.04 x86-64 runners.
- Each worker received 32 tiles. Pixels: worker-01 8,355,840; worker-02 8,355,840; worker-03 8,355,840; worker-04 8,110,080 (the final 2-row remainder tile is assigned to worker-04).
- Distributed wall time: **62.458039 s**.
- Serial Python reference: **226.988064 s**. Ratio versus Python: **3.634×**.
- Serial native reference: **4.945614 s**. Distributed/native-serial ratio: **0.079×**. In other words, this four-runner distributed execution was about **12.6× slower** than running the same native workload serially on worker-01. This is the relevant native-to-native comparison; do not present the 3.634× Python ratio as evidence of distributed speedup.
- Aggregate native compute time across all workers: **5.035325 s**; per-worker compute: worker-01 1.332890 s, worker-02 1.021998 s, worker-03 1.430777 s, worker-04 1.249660 s. Max/min ratio **1.4**, demonstrating that tile interleaving corrected the computational-load imbalance.
- Each remote worker made 8 pipelined RPC calls for 32 tiles and opened 4 persistent connections plus reused those 4 for subsequent batches. Compressed tile output bytes: worker-02 416,865; worker-03 416,847; worker-04 395,785 (1,229,497 bytes total).
- Per-worker accumulated RPC round-trip timings were 201.503318 s, 207.332577 s, and 199.525131 s respectively. These are sums over concurrent RPC calls, not wall-time values. Together with the approximately 62.46 s critical-path wall time and roughly 5.04 s of aggregate compute, they indicate the remote transport path dominates.
- Both reference SHA-256 values and distributed image SHA-256 are exactly `3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0`. Artifact ID: `18143338464`; name: `matrixflow-mandelbrot-52518999306`.

Engineering interpretation and next test:
- Equalizing pixel and compute work exposed, rather than solved, the bottleneck: all four nodes now compute in roughly 1.0–1.4 seconds, but end-to-end wall time remains 62.46 seconds.
- The tile result path currently traverses worker TCP sockets over the routed user-space IPv4 TUN fabric. The next experiment should compare this to an authenticated worker-to-controller Mux stream proxy for tile RPC: keep the TLS-pinned, GitHub-authenticated worker sessions, have worker-01 open an allowlisted stream via the controller to a selected worker's loopback tile service, and carry the framed tile batch over that stream without the inner TCP-over-TUN path.
- Keep the four-worker TUN peer-routing qualification enabled separately. Do not remove or weaken the established secure overlay. Retain tile length validation, per-tile SHA-256 checks, run/generation/epoch binding, source/target authorization, bounded streams, retry handling, and both serial reference checks.
- Acceptance criteria for the direct-Mux experiment: all four workers perform 32 tiles each with max/min compute ratio near the interleaved baseline; at least four persistent Mux tile streams per remote worker are reused; all tile hashes and both serial reference hashes match; compare full wall time directly to the 4.945614 s native serial baseline; report Mux and TUN results separately.

## Distributed FP4 LUT/ALU over authenticated Mux — secure four-worker execution and byte-exact correctness PASSED; scaling not yet achieved — 2026-12-29

The distributed FP4 implementation is running on `matrixflow-internal-network-secure-v1`, without changing `main`. Implementation commits include `5df33c9c582d6e2baca1fc7aa32cb0770afeef34` (secure workflow integration) and `8c56a6358d1ac8b7bcb7d668b86791a37eb4e04e` (Pinggy-first ingress with Cloudflare fallback). The subsequent ledger-only commit records the final hosted qualification below.

Implementation:
- Exposes the existing C FP4 fabric as a bounded shard kernel for all 16 two-input LUT functions and the composed four-bit ADD/XOR/AND/OR ALU.
- Each worker runs a loopback-only shard service on port 24003. Worker-01 reaches workers 02–04 through controller-proxied, authenticated Mux streams with exact operation allowlists and generation/epoch binding.
- Deterministic global-index partitions support 1, 2 and 4 active workers, with four compute slots per active worker. Shard responses are validated for identity, task/range metadata, payload length and SHA-256 before ordered reassembly.
- Six logical workload profiles cover 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB and 4 MiB. These are benchmark input profiles, not assertions about the hosted VMs' physical cache capacities.

Hosted qualification:
- Initial Cloudflare Quick Tunnel attempt [run 52537308074](https://github.com/pirateal/MatrixFlow/actions/runs/52537308074): preflight passed, but the Quick Tunnel hostname did not resolve through system DNS or the configured DoH fallbacks within the five-minute gate. No FP4 network compute occurred in that attempt.
- Corrected Pinggy-first attempt [run 52541205539](https://github.com/pirateal/MatrixFlow/actions/runs/52541205539), commit `8c56a6358d1ac8b7bcb7d668b86791a37eb4e04e`: all six workflow jobs completed successfully (preflight, controller and four workers).
- Controller log confirms all four workers authenticated, then reports `ALL_WORKERS_READY`. The routed IPv4 overlay passed all 12 directed peer exchanges: 648 packets, 428,232 bytes total and zero dropped packets.
- The controller opened authenticated FP4 Mux proxy streams to workers 02, 03 and 04. Worker-side logs contain `FP4_SHARD_SERVED` records for both LUT2 and ALU4 tasks, demonstrating actual remote execution rather than worker startup alone.
- The report records **36/36 PASS cases**: 2 modes × 6 working-set profiles × 3 worker counts. `all_hashes_match=true`; every assembled result SHA-256 equals its single-runner reference SHA-256.
- Across the 12 four-worker cases, each remote worker completed 48 FP4 shard RPCs. Remote wire bytes: worker-02 1,065,816; worker-03 1,065,854; worker-04 1,065,859 (3,197,529 bytes total). The run used four compute slots per active worker and reused persistent Mux sessions.
- The existing Mandelbrot stages then ran and completed; the controller reported passing static Python, static native and dynamic Python image checks. The native image digest matched the serial reference digest.

Performance interpretation — correctness passed, speedup did not:
- For the four-worker LUT2 cases, distributed end-to-end time ranged from **0.328 s to 0.490 s**, while the recorded single-runner native kernel reference ranged from **0.033 s to 0.047 s**.
- For the four-worker ALU4 cases, distributed end-to-end time ranged from **0.259 s to 0.361 s**, while the single-runner native kernel reference ranged from **0.0022 s to 0.0030 s**.
- Therefore, none of the four-worker cases demonstrates a speedup. The current per-shard task is too small relative to scheduling, RPC, transport, validation and reassembly overhead. ALU4 is especially compute-light, so the communication cost dominates.
- Measurement caveat: distributed time is end-to-end, whereas the single-runner reference field is native-kernel time. This is intentionally conservative for an application-level comparison, but it is not a like-for-like transport-only measurement. A follow-up must compare equivalent local and remote execution paths and report kernel time and end-to-end time separately.

Artifacts and next qualification:
- FP4 report artifact: `matrixflow-distributed-fp4-52541205539`, artifact ID `18153676197`. It contains the per-case hashes, timings, shard counts, RPC counts, wire bytes and worker records.
- Next performance experiment: batch substantially more FP4 operations into each remote request, retain persistent streams, and measure larger compute-dense tiles. Add equivalent single-runner full-path measurements so network overhead and compute scaling can be separated. Keep exact-hash checks and the secure overlay qualification enabled.
- Status: **distributed execution and correctness qualified on four hosted Ubuntu x86-64 runners; performance scaling remains open.** Do not claim four-node speedup from this run.


## Scaled distributed FP4 benchmark — implementation committed; hosted measurement in progress — 2026-12-29

The first secure four-worker FP4 qualification passed all 36 correctness cases, but exposed that per-shard compute was too small relative to network, scheduling and validation overhead. The next benchmark iteration changes the measurement and workload design without weakening the authenticated Mux path.

Implementation commits:
- `3271fd8e51badc809a94bb4696931f00ebfcee5b`: benchmark now tests requested work scales 1×, 4× and 16× across the two FP4 modes, six logical working sets, and 1/2/4 worker counts. The report records actual lane-operation count and effective scale, including when the 4096-repeat C ABI cap limits the requested scale.
- The one-worker/four-slot case is now the matched full-path baseline. Comparison timing includes task scheduling, shard calls, output validation, reassembly and final SHA-256 verification. Native serial kernel time is reported separately instead of being used as the distributed speedup denominator.
- Added a regression test that increased inner repetitions preserve byte-exact output, and that repeated RPCs reuse a persistent connection.
- `800df8f01567b317734e3667e81c3d9e81c21544`: controller completion validation now accepts schema v2, validates the complete 108-case matrix (2 modes × 6 sizes × 3 work scales × 3 worker counts), checks actual work counts and every result/reference SHA-256 pair, and permits a 64 KiB summary. The Mux frame ceiling remains 96 KiB.

Hosted validation:
- [FP4/Mandelbrot workflow run 52545279449](https://github.com/pirateal/MatrixFlow/actions/runs/52545279449), commit `800df8f01567b317734e3667e81c3d9e81c21544`: preflight passed, including C compilation, the local shard-service and repeated-output tests, TLS/Mux/rendezvous/TUN tests, and Mandelbrot regression tests. At the time of this ledger update, controller and all four worker jobs were active; the 108-case report had not yet been produced.
- [Secure Network Preflight run 52545279315](https://github.com/pirateal/MatrixFlow/actions/runs/52545279315) also passed on the same commit.
- Concurrent legacy recovery qualifications triggered by the shared overlay source path encountered GitHub API HTTP 403 responses during worker rendezvous/rejoin and controller authentication timeouts. A separate ingress-failover controller also timed out while its watchdog remained in the `starting` state. These are control-plane/ingress failures in those separate qualifications, not failures of FP4 output correctness. The exact 403 cause is not yet established; do not label it a rate limit or permission defect without the response body.

Acceptance criteria for closing this benchmark iteration:
- The controller authenticates all four workers and passes the existing 12 directed peer exchanges with zero dropped packets.
- All 108 benchmark cases complete and the report is schema v2 with exact result/reference hash equality.
- Performance comparisons use `speedup_vs_single_worker_full_path`, with `serial_kernel_seconds` retained as a separate measurement. Report the actual scale, effective scale and operations per case.
- Treat a result above 1.0 as a measured speedup only for the tested runner cohort and workload. Otherwise keep the performance bottleneck open and investigate fused multi-stage FP4 work to amortize the secure transport path.


## FP4 benchmark hardening — 16-shard matched plan and API backoff — implementation and preflight passed; distributed run in progress — 2026-12-29

Follow-up work after the first 36-case distributed FP4 success:

- `3271fd8e51badc809a94bb4696931f00ebfcee5b` adds three requested work levels (1×/4×/16×) and matched full-path timing against a one-worker/four-slot baseline. Native serial kernel time remains a separate metric.
- `800df8f01567b317734e3667e81c3d9e81c21544` updates controller validation for schema v2, all 108 combinations, work-scale and lane-work metadata, and every result/reference SHA-256 pair.
- `8bb94a596327ba838287cd3d1e453407350e2436` instruments GitHub REST failures with safe status, response message, request ID and rate-limit headers; retries only explicitly rate-limited idempotent GET requests; and backs off issue-comment rendezvous polling from 2 seconds to a 15-second ceiling. Credentials are not logged.
- `d41fd8dbea145162085013370c33158dd0e48842` changes the comparison to a fixed partition of 16 disjoint shards for 1, 2 and 4 worker configurations (with four slots per worker). Thus task count, lane ranges, output reassembly and hash work are held constant; only the number of machines executing concurrently changes.
- `805c3de6c161def85616ce214bd3ea7529026480` corrects the test fixture for a 1,003-lane uneven partition; `11d0392a50c7ccf405cfe1e899ef742a991aa0fc` corrects the test import syntax.

Preflight evidence:
- The network preflight [run 52547996058](https://github.com/pirateal/MatrixFlow/actions/runs/52547996058) passed on commit `11d0392a50c7ccf405cfe1e899ef742a991aa0fc`.
- The main FP4 preflight in [run 52547996033](https://github.com/pirateal/MatrixFlow/actions/runs/52547996033) passed on the same commit. It includes the new fixed-16-shard coverage test, repetition/output identity test, persistent RPC reuse test, C logic checks, TLS/Mux/TUN and Mandelbrot regression suite.
- The new GitHub REST diagnostic tests passed in the prior main preflight on commit `8bb94a596327ba838287cd3d1e453407350e2436`: a secondary-rate-limit 403 is retried for GET only, while a non-retryable integration-permission 403 is surfaced without retry. Neither test logs the token.
- One parallel Cloudflare Quick Tunnel qualification still failed because its `trycloudflare.com` hostname did not resolve on worker machines. The Pinggy-first FP4 run is a separate ingress path; this DNS failure is not evidence of FP4 kernel failure.
- Main benchmark run [52547996033](https://github.com/pirateal/MatrixFlow/actions/runs/52547996033) has passed preflight and allocated its controller plus four worker jobs. At ledger update time it had not yet published an artifact or completed the 108-case matrix.

Acceptance remains: all four workers authenticate; overlay peer checks pass with zero drops; all 108 cases pass exact hashes; and per-case distributed full-path time is compared with the matched one-worker full-path baseline. No speedup is claimed until that artifact is verified.

## 2026-12-30 NAT diagnostic correction

Review found that the first STUN probe read the local socket address immediately after binding to `0.0.0.0`, before selecting the route. The resulting local `private_lan` classification in run 52572571257 was not a valid measurement. Fixed in [commit ecbb01c](https://github.com/pirateal/MatrixFlow/commit/ecbb01ca27068d578823a4824f5f3b45d991b47d): connect the UDP socket to the STUN server first, then read the selected local source address; classify wildcard `0.0.0.0` as `unspecified`. Tests updated. A new dual-architecture run will determine the actual egress-interface category. No DNS write was made.

## 2026-12-30 — wstunnel and NAT diagnostic qualification

Run [52573892998](https://github.com/pirateal/MatrixFlow/actions/runs/52573892998) passed the wstunnel v11.1.0 authenticated WSS reverse-TCP test on Ubuntu x86-64 and ARM64. Both fetched a pinned HTTPS origin through the reverse tunnel; the 1 MiB payload SHA-256 matched `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`. Loopback timings: 6.517 ms x86-64 and 7.629 ms ARM64 (not WAN measurements). The HTTP upgrade path used a per-run random secret. Cross-runner WAN/recovery remains untested.

The corrected NAT path diagnostic also passed on both architectures: the UDP route is selected before local source inspection; both report a private local source, two-of-three HTTPS public IPv4 consensus and matching HTTPS/STUN public-address fingerprints. This indicates outbound NAT only; inbound reachability remains untested. Bore's local authenticated tunnel passed, but the public `bore.pub:7835` control endpoint refused connection. GOST public Wisper HTTP returned 503 and remains under investigation; do not mark it successful.


### GOST package lab follow-up — run 52573892998

GOST 3.3.3 local TCP and UDP forwarding passed on both architectures. TCP 1 MiB HTTPS payload hash matched `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`. UDP echoed 128 packets / 153,600 bytes, SHA-256 `05814e4d0d81219a4529492be626e3bd687a667f066b9f1b2bda7850697458bf`, 54.116 ms. The Wisper public HTTPS 503 was caused by the test harness trying to bind its origin to the same port 8443 as the earlier TCP origin (address already in use). Fixed in commit [071b751](https://github.com/pirateal/MatrixFlow/commit/071b751ead2ceb840a521cd568aa66094b24ecdf) by isolating the Wisper origin on port 8445. Public Wisper qualification remains pending rerun; do not label the provider itself failed.


## Pinggy TCP mixed-architecture qualification update — 2026-12-30

- Existing hosted Pinggy TCP four-worker recovery run [52461849617](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617) passed on four Ubuntu x86-64 workers: 12 directed routes (all worker pairs in both directions), 16,431 bytes per route, SHA-256 result reports, and successful recovery/rejoin after worker-01 disconnect. This does not qualify ARM64.
- Updated `.github/workflows/matrixflow-pinggy-four-worker-recovery.yml` on `matrixflow-internal-network-secure-v1` to run two workers on `ubuntu-24.04` x86-64 and two on `ubuntu-24.04-arm` ARM64, assert `uname -m`, and inject a Pinggy-only tunnel drop/restart (no Cloudflare fallback in this qualification).
- First mixed-run attempt [52681642100](https://github.com/pirateal/MatrixFlow/actions/runs/52681642100) failed in preflight before networking because `tun_mux_overlay.py:1362` had an indentation error. The FP4 service condition was corrected; a subsequent branch commit normalized the adjacent lattice/FP4/tile service allowlist indentation.
- Corrected preflight run [52681861839](https://github.com/pirateal/MatrixFlow/actions/runs/52681861839) passed Python compilation, ingress watchdog tests, WebSocket + pinned inner-TLS integration, five TLS stream tests including wrong-pin rejection, concurrent Mux streams, authenticated bidirectional peer TCP routes (262,180-byte results in both directions), nine bridge resilience tests, 24 overlay/controller tests, and local four-client overlay routing.
- At the time of this entry, run 52681861839 had its controller and four hosted worker jobs queued. Several other multi-job networking workflows were simultaneously active on the same branch commit. Therefore the mixed-architecture **public Pinggy TCP route and reconnect remain NOT YET QUALIFIED**. Do not promote this to a pass until the controller log records all four authenticated worker links, all-to-all overlay payload/hash checks in both directions, a Pinggy tunnel interruption, fresh Pinggy endpoint publication, all workers rejoining, and the second-generation route/hash checks.
- No merge to `main` was performed. No validation emails were added by this qualification.
