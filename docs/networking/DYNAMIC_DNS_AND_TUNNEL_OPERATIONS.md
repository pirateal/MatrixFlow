# MatrixFlow Dynamic DNS and Tunnel Operations

**Reviewed:** 2026-12-30  
**Branch:** `matrixflow-internal-network-secure-v1`  
**Scope:** Dynamic DNS, changing public IP addresses, outbound reverse tunnels, and qualification of third-party transport packages.

## Latest hosted qualification — 2026-12-30

The combined DDNS and tunnel-package lab completed successfully in [workflow run 52571166013](https://github.com/pirateal/MatrixFlow/actions/runs/52571166013).

**Dynamic DNS**
- 23 unit tests passed, covering all four provider adapters plus the persistent monitor's debounce, change-only updates, rate limit, state-file binding, failure sanitization and dry-run.
- `systemd-analyze verify` passed for `experiments/network_node/systemd/matrixflow-ddns.service`.
- A live 2-of-3 public IP detection check passed and returned a globally routable runner egress IP. It ran in `--dry-run`; **no DNS API/provider record was modified**.
- This validates the detector and monitor logic, not a production DNS update. It does not make the GitHub runner's egress IP a reachable endpoint.

**Cross-architecture package lab**
- frp 0.73.0 passed token-authenticated WebSocket/TLS 1 MiB HTTPS probe on x86-64 and ARM64.
- Chisel 1.13.1 passed authenticated reverse SSH/HTTP 1 MiB HTTPS probe on x86-64 and ARM64.
- All four payload hashes were identical: `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`.
- GOST 3.3.3 passed TCP forwarding (1 MiB HTTPS payload) on both architectures with the same hash. It also passed 128 UDP echo datagrams × 1,200 bytes on both architectures; total UDP payload was 153,600 bytes and the hashes matched: `05814e4d0d81219a4529492be626e3bd687a667f066b9f1b2bda7850697458bf`.
- Bore 0.6.0 passed a local authenticated-server TCP tunnel test with a 1 MiB HTTPS payload and the same payload hash. The optional public `bore.pub` endpoint was **unavailable** in this run: the client could not connect to its control port 7835. The public-relay step is informational, so it did not mask the successful local package qualification.

**Qualification boundary:** frp, Chisel, GOST and local Bore tests were same-runner loopback tests on their respective architectures. They establish installability/configuration and payload correctness, not cross-runner NAT traversal, public DNS, long-term availability, failover, or equivalent behavior to MatrixFlow's four-worker overlay. No tunnel package replaces MatrixFlow's authentication and route policy.

## NAT path diagnostic — hosted read-only result (2026-12-30)

Implementation:
- `experiments/network_node/nat_path_diagnostics.py`
- `experiments/network_node/nat_path_diagnostics_test.py`

The latest diagnostic workflow [run 52572571257](https://github.com/pirateal/MatrixFlow/actions/runs/52572571257) completed both x86-64 and ARM64 read-only jobs successfully:
- Both observed a 2-of-3 HTTPS public IPv4 consensus.
- Both received a valid IPv4 STUN Binding Success response from `stun.l.google.com:19302`.
- HTTPS and STUN address comparison returned `same_address` on both.
- The original report classified the local source as `private_lan`, but a subsequent code review found that it sampled `getsockname()` immediately after binding to `0.0.0.0`, before the UDP route was selected. **That local-interface classification is invalid and withdrawn.** The HTTPS/STUN public-address comparison remains a valid observation, but it does not reveal the local interface address.
- The report emitted only short SHA-256 fingerprints, not the raw public address or mapped port.

Interpretation: the HTTPS public-IP check and STUN server observed the same public IPv4 address on both runners. This is an egress-path comparison only. It does **not** prove inbound reachability, port forwarding, NAT type, endpoint-independent mapping across destinations, or suitability for a DDNS record. The original local-interface classification was withdrawn; the probe now selects the route with a UDP connect before reading the local source address. It makes no DNS change and sends no inbound probe.

This makes the hosted-runner decision clear: do not publish the runner egress IP as a stable service address. Use a reverse tunnel or the MatrixFlow controller relay. Use DDNS only on a persistent controller endpoint whose inbound path has been separately qualified.

## 1. Do not confuse DNS with reachability

Dynamic DNS changes the IP address associated with a DNS name. It does not:
- open a router port;
- bypass carrier-grade NAT (CGNAT);
- create an inbound firewall mapping;
- keep an ephemeral GitHub runner alive;
- authenticate a MatrixFlow worker;
- create a MatrixFlow virtual route.

A DNS record pointing at a GitHub Actions runner's public egress address is not a way to reach that runner from the internet. The hosted runner is still behind the platform's network boundary. Use a reverse tunnel or MatrixFlow's existing outbound controller relay for ephemeral runners.

Dynamic DNS is appropriate when the controller runs at a stable location whose public address changes, and that location is actually reachable (for example, globally routable IPv4/IPv6 with carefully scoped firewall/router forwarding). When the controller is behind CGNAT or inbound ports cannot be forwarded, use an outbound reverse tunnel or named managed tunnel instead.

## 2. MatrixFlow provider adapters

Implementation:
- `experiments/network_node/dynamic_dns.py`
- `experiments/network_node/dynamic_dns_test.py`

The initial adapters are:

| Provider | Credential | API operation | Current qualification |
|---|---|---|---|
| Cloudflare | `CF_API_TOKEN`, `CF_ZONE_ID`, `CF_RECORD_ID` | Read then PATCH an existing A/AAAA record; verify exact hostname/type/content | Mocked API tests; no live DNS update performed |
| DuckDNS | `DUCKDNS_TOKEN` | HTTPS update endpoint; token is part of DuckDNS's documented query contract | Mocked response/IPv4-family tests; no live update |
| deSEC | `DESEC_TOKEN` | HTTPS update endpoint using an Authorization token header; preserve the other IP family | Mocked response and header tests; no live update |
| No-IP | `NOIP_DDNS_USERNAME`, `NOIP_DDNS_PASSWORD`, `NOIP_USER_AGENT` | HTTPS DDNS-key Basic Auth update endpoint | Mocked response/auth tests; no live update |

The public-address detector queries three independent IP-check endpoints and requires two agreeing answers (2-of-3). It refuses to update when:
- fewer than two sources return a valid public address;
- sources disagree;
- the address is private, loopback, link-local, reserved or otherwise non-global;
- the selected provider or its required credentials are missing;
- the Cloudflare record ID points at a different hostname or IP family.

The Cloudflare adapter reads the record before writing, skips an already-correct value, updates only the record content and TTL, and verifies the returned hostname/type/address. Provider credentials are read from the process environment, never command-line arguments. Do not enable shell tracing around a token-bearing process. DuckDNS's protocol puts its token in the HTTPS query string, so never log the request URL.

### Safe test command

A dry run with a known public test address performs no provider write:

```bash
python experiments/network_node/dynamic_dns.py \
  --provider desec \
  --hostname node.example.org \
  --ip 8.8.8.8 \
  --dry-run
```

To test public IP detection without updating DNS:

```bash
python experiments/network_node/dynamic_dns.py \
  --provider desec \
  --hostname node.example.org \
  --dry-run
```

A live update requires an actual hostname under the user's control and a provider credential with only the necessary record-edit permissions. Do not use a hosted runner egress IP for a permanent DNS record.

## 3. Tunnel package comparison

The package lab is in `.github/workflows/matrixflow-dynamic-dns-and-tunnel-lab.yml`. It uses a deterministic 1 MiB HTTPS probe with a pinned self-signed test CA and SHA-256 comparison. Its purpose is to prove that the tunnel carried the intended application bytes, not merely that a process started or a public port was allocated.

| Package | Role | Useful capabilities | Current qualification |
|---|---|---|---|
| MatrixFlow MuxTunnel + TUN | Core authenticated worker fabric | Worker identity, generation/epoch fence, named streams, packet routing, quotas | Four-runner overlay/recovery hosted-qualified; keep as default |
| frp 0.73.0 | General reverse proxy / tunnel | TCP/UDP, WebSocket carrier, transport choices, proxy/server roles | Local same-runner 1 MiB TLS payload hash passed on x86-64 and ARM64 |
| Chisel 1.13.1 | SSH-encrypted reverse forwarding | Simple reverse TCP, HTTP/WebSocket carrier, authenticated reconnecting sessions; recent stable releases add SOCKS5 UDP | Local same-runner 1 MiB TLS payload hash passed on x86-64 and ARM64 |
| Bore 0.6.0 | Minimal public TCP relay | Outbound TCP forwarding to `bore.pub`, random high port | Public relay round trip still pending; two preflight attempts exposed hostname-validation errors in our test harness, not a confirmed Bore transport failure |
| GOST 3.3.3 | Broad routing/tunnelling toolkit | TCP/UDP, reverse tunnels, WS/WSS, HTTP/2, QUIC, TUN/TAP, routing and admission controls | Local TCP and UDP package tests passed on x86-64 and ARM64; public Wisper HTTP check exposed a test-harness port collision (origin reused TCP probe port), fixed by isolating Wisper on 8445; public HTTPS qualification rerun pending |\n| wstunnel 11.1.0 | WebSocket reverse tunnel | TCP/UDP forwarding, WSS, path-prefix restriction, optional HTTP/2/WebTransport modes | Same-runner authenticated reverse TCP over WSS passed on x86-64 and ARM64; 1 MiB SHA-256 exact; cross-runner WAN not yet tested |
| ddclient / inadyn | Existing DDNS clients | Run a standard DNS updater instead of owning a custom daemon | Research / compatibility comparison only; not yet tested |

### How to interpret the frp and Chisel results

Hosted workflow [run 52569536577](https://github.com/pirateal/MatrixFlow/actions/runs/52569536577) passed:
- DDNS provider mock tests (15 tests);
- frp 0.73.0 on `ubuntu-24.04` x86-64;
- frp 0.73.0 on `ubuntu-24.04-arm` ARM64;
- Chisel 1.13.1 on both architectures.

Both packages carried a 1,048,576-byte HTTPS payload matching SHA-256:

`3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`

The frp test used token authentication, WebSocket transport and the frp TLS option. The Chisel test used an authenticated reverse tunnel. The origin HTTPS certificate was verified by curl inside each tunnel.

**Limit:** each package's relay server and client ran on the same hosted VM, using loopback transport. These tests prove both binaries/configurations work on x86-64 and ARM64 and preserve payload bytes. They do not yet prove cross-runner NAT traversal, WAN throughput, failure recovery, or superiority to MatrixFlow's existing MuxTunnel.

The first Bore test run failed before creating a relay because the local HTTPS certificate was issued for `bore.pub`, while its preflight requested `127.0.0.1`. A follow-up corrected the local hostname verification and is running as [run 52570189511](https://github.com/pirateal/MatrixFlow/actions/runs/52570189511). Do not classify Bore as pass/fail until the public `bore.pub` endpoint receives the pinned HTTPS request and the 1 MiB SHA-256 matches.

## 4. Candidate architecture

Use the transport that solves the actual network boundary:

### A. Reachable home / workstation controller with a changing ISP address

- Run the MatrixFlow DDNS monitor next to the controller.
- Update only an owned DNS A/AAAA record.
- Require two-of-three public-IP agreement.
- Ensure router forwarding and host firewall rules expose only a deliberately chosen ingress port.
- Keep the controller HTTP gateway and worker Mux endpoint separate.
- Verify DNS resolution and an application health endpoint from outside the home network.
- If the ISP uses CGNAT or blocks inbound ports, this approach cannot make the host reachable; switch to a reverse tunnel.

### B. Hosted GitHub Actions workers

- Keep the run-scoped GitHub rendezvous as the identity/control-plane source.
- Workers initiate outbound sessions to the controller.
- Use MatrixFlow TLS 1.3 + MuxTunnel + IPv4 TUN as the internal route.
- Cloudflare Quick Tunnel or a raw-TCP relay may be used as an external edge for the controller, but the MatrixFlow inner TLS pin and worker admission remain mandatory.
- Do not create long-lived DNS records from ephemeral runner egress IPs.

### C. Stable browser dashboard

The browser must use a controller HTTP gateway:

```text
Browser
  -> public HTTPS ingress / DDNS name
  -> controller HTTP gateway (operator authentication, policy, audit)
  -> named MatrixFlow Mux service stream
  -> worker telemetry or model broker
```

The browser must not speak the worker Mux framing directly, and public ingress must not expose worker SSH, the TUN subnet, Ollama port 11434, API keys or arbitrary host/port proxying.

## 5. Qualification checklist for every candidate

A provider or package is not "working" merely because it prints a URL or opens a local TCP port. The minimum qualification ladder is:

1. Binary checksum or pinned package version is verified on x86-64 and ARM64.
2. Tunnel process starts with a bounded startup deadline.
3. Server identity is validated (pinned certificate, trusted CA, or package-supported authenticated identity).
4. The remote side can resolve/reach the actual advertised endpoint.
5. An application health response contains an expected unique marker.
6. A 1 MiB known payload traverses the path and SHA-256 matches.
7. Bidirectional transfer succeeds.
8. Concurrent streams or packets work without cross-stream corruption.
9. Kill the client, server, and relay separately; verify bounded reconnect/failover and no stale generation.
10. Test a true two-runner x86↔ARM path. A one-host loopback test is an architecture/configuration check only.
11. Test sustained transfer, loss, RTT, connection setup, resource use and provider limits.
12. Record whether the package can carry TCP only, UDP, full TUN packets, or arbitrary network routes. Never generalise beyond the observed test.

## 6. Security and deployment boundaries

- A public relay is a byte forwarder, not an identity authority.
- Keep MatrixFlow's TLS 1.3 and run-scoped worker admission inside external tunnels.
- Do not place tokens in URL paths, command-line arguments, artifacts, or logs.
- Use a least-privilege DNS API token limited to the one zone/record when the provider supports it.
- DDNS IP detection should fail closed on disagreement.
- Make updates change-only, rate-limited and atomic; preserve IPv4/IPv6 family independently.
- Keep a last-known-good DNS record until a replacement address has passed reachability checks where the provider permits a staged check.
- Do not write real DNS until the user supplies an owned hostname and deliberately provisioned provider secret.

## 7. Current next experiments

1. Complete the Bore public relay trial with correct TLS hostname validation and external HTTPS/SHA check.
2. Add a GOST 3.3.3 x86-64/ARM64 local package lab for a reverse TCP/UDP tunnel and compare its complexity against frp and Chisel.
3. Add an actual frp UDP datagram echo test and a Chisel SOCKS5 UDP test; TCP payload pass is not a UDP pass.
4. Compare one cross-runner pair using the same public relay topology, without weakening authentication.
5. Build a long-running DDNS monitor only after the one-shot updater is verified, including change detection, debounce, minimum update interval, atomic state, health checks and a systemd unit.
6. Prove whether a stable home controller is publicly reachable or behind CGNAT before recommending DDNS over reverse ingress.
7. Integrate a browser HTTP gateway through a named MatrixFlow Mux service only after the worker network is ready.

## 8. Upstream documentation

- [Cloudflare dynamic-IP record guidance](https://developers.cloudflare.com/dns/manage-dns-records/how-to/managing-dynamic-ip-addresses/)
- [Cloudflare DNS record edit API](https://developers.cloudflare.com/api/dns/records/methods/edit/)
- [DuckDNS update API](https://www.duckdns.org/spec.jsp)
- [deSEC dynamic DNS API](https://desec.readthedocs.io/en/latest/dyndns/update-api.html)
- [No-IP update API](https://developer.noip.com/reference/nic_update)
- [frp documentation](https://gofrp.org/en/docs/overview/)
- [Chisel](https://github.com/jpillora/chisel)
- [Bore](https://github.com/ekzhang/bore)
- [GOST v3 documentation](https://v3.gost.run/en/)


### Diagnostic correction (2026-12-30)

The first implementation read the UDP socket address immediately after binding to `0.0.0.0`. That captured the wildcard bind, not the selected egress interface. The resulting `private_lan` classification in run 52572571257 was a measurement bug and must not be used. Commit [ecbb01c](https://github.com/pirateal/MatrixFlow/commit/ecbb01ca27068d578823a4824f5f3b45d991b47d) now connects the UDP socket to the STUN peer before reading `getsockname()`, and explicitly classifies `0.0.0.0` as `unspecified`. The dual-architecture diagnostic is being rerun. The HTTPS/STUN address fingerprint comparison in the earlier run is still valid; only the local-interface classification is withdrawn.

### wstunnel and corrected NAT results (run 52573892998)

- [GitHub Actions run 52573892998](https://github.com/pirateal/MatrixFlow/actions/runs/52573892998) passed the wstunnel v11.1.0 package job on Ubuntu x86-64 and ARM64.
- Both architectures used WSS with a fresh random HTTP upgrade-path prefix, reverse TCP forwarding to a pinned HTTPS origin, and a 1,048,576-byte payload. Both payloads matched SHA-256 `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`.
- Observed loopback transfer times were 6.517 ms (x86-64) and 7.629 ms (ARM64). These are local package/configuration checks, not WAN throughput measurements.
- The corrected NAT probe passed on both architectures. It now selects the UDP route before reading the socket's local address. Both runners reported `private_lan` local source classification, two-of-three HTTPS public IPv4 consensus, and matching HTTPS/STUN public-address fingerprints. This supports outbound NAT; inbound reachability was not tested. Do not publish a DDNS A record for an ephemeral hosted runner.
- Bore's local authenticated reverse tunnel passed a 1 MiB pinned-HTTPS hash check, but its public control endpoint `bore.pub:7835` refused the connection. That is public relay unavailability in this run, not a failure of Bore's local tunnel implementation.
- GOST's two architecture jobs were still running when this note was prepared. The Wisper public endpoint test needs the captured HTTP headers/body and connector log before classifying the 503; do not count it as a pass.


### GOST 3.3.3 diagnostic correction

The GOST package jobs in run [52573892998](https://github.com/pirateal/MatrixFlow/actions/runs/52573892998) passed their local TCP and UDP forwarding tests on x86-64 and ARM64. TCP transferred 1 MiB with SHA-256 `3a814d27145f9540c495715da2f85208f3805c323d7da3e9867df2992be4432d`. UDP echoed 128 packets / 153,600 bytes with SHA-256 `05814e4d0d81219a4529492be626e3bd687a667f066b9f1b2bda7850697458bf` in 54.116 ms.

The Wisper public HTTPS subtest returned HTTP 503, but log review found a harness error: the new Wisper origin attempted to bind port 8443 while the preceding GOST TCP origin still owned it (`OSError: [Errno 98] Address already in use`). This is not evidence of a Wisper service failure. The test now uses a separate origin port 8445; a fresh public-endpoint run is required before classifying Wisper.
