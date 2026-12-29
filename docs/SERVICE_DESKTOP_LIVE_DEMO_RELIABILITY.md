# Service Desktop live-demo reliability

Status: live-demo launcher correction committed; current end-to-end public URL qualification is run-specific.

## Incident

The browser was given a Cloudflare Quick Tunnel hostname that returned `DNS_PROBE_FINISHED_NXDOMAIN`.

The first live-demo run was `52599476104`. The workflow extracted a Quick Tunnel hostname, but its own DNS/HTTP check did not pass before the runner was stopped. Inspection of that run's downloaded connection artifact confirmed that `connection.txt` contained the literal suffix `\\n`, not just a normal newline. The tunnel process is owned by the ephemeral GitHub Actions runner. When that process/job stops, the temporary Quick Tunnel endpoint is no longer a valid service address. A hostname printed by `cloudflared` is only a candidate address, not proof that public DNS and HTTPS are ready.

## Earlier MatrixFlow evidence to reuse

The Quick Tunnel / reverse-controller approach was already exercised successfully in earlier MatrixFlow workflows:

- [Run 51804381481](https://github.com/pirateal/MatrixFlow/actions/runs/51804381481): two independent user runners exchanged and acknowledged a 16 KiB binary message through a loopback controller exposed by Cloudflare Quick Tunnel.
- [Run 51804739203](https://github.com/pirateal/MatrixFlow/actions/runs/51804739203): eight-worker MFC1 logical mesh passed 56/56 directed deliveries and 56/56 acknowledgements through the temporary Cloudflare endpoint.
- [Run 51893650759](https://github.com/pirateal/MatrixFlow/actions/runs/51893650759) and [run 51893847116](https://github.com/pirateal/MatrixFlow/actions/runs/51893847116): four- and eight-flow cross-runner TCP streams passed over the MatrixFlow overlay.

The proven pattern is: start a loopback-only controller; start `cloudflared`; publish a run-scoped endpoint; have a separate runner resolve and call its public health route with bounded retries; only then start application traffic. Keep the gateway process alive until the remote client has completed its task. Do not infer readiness from the tunnel URL appearing in the log.

## Confirmed upstream Quick Tunnel DNS incident

Cloudflare maintainers acknowledged delayed Quick Tunnel DNS publication in [cloudflared issue #1835](https://github.com/cloudflare/cloudflared/issues/1835) on December 17, 2026. Reports include newly issued hostnames remaining NXDOMAIN while the tunnel itself had registered and connected over QUIC. The issue records measured DNS delays of 4.5–7.5 minutes, a 381-second publication delay, and other hostnames taking more than 10 minutes or roughly 22 minutes. A December 24 retest observed Google DNS-over-HTTPS return an A record while Cloudflare DoH still returned a cached NXDOMAIN. The issue recommends waiting for a DoH answer before presenting the URL and not restarting the tunnel during propagation.

Our exact failure in run #52603918601 matched this incident:
- `cloudflared` registered a tunnel connection to Cloudflare edge `ord11`.
- cloudflared's own DNS, QUIC and TCP prechecks all passed.
- After 120 local HTTPS attempts over about four minutes, the generated `denver-commerce-saturday-coal.trycloudflare.com` name still returned `curl: (6) Could not resolve host`.
- No HTTP request reached Nginx because the hostname itself did not resolve.

### Corrective implementation

The current live-demo workflow uses one uninterrupted Quick Tunnel and:
1. Polls Google DNS-over-HTTPS and Cloudflare DNS-over-HTTPS in parallel for the A record, for up to 30 minutes.
2. Requires both independent resolvers to return a valid IPv4 answer before attempting public health.
3. Uses `curl --resolve HOST:443:IP` with an address returned by DoH. This keeps the original hostname for TLS SNI and HTTP Host while bypassing a stale NXDOMAIN in the runner's local stub resolver.
4. Performs the authenticated public `/healthz` check over IPv4.
5. Publishes the URL and encrypted credential artifact only after these checks pass.
6. Does not restart `cloudflared` during DNS propagation. A new Quick Tunnel would generate a different hostname and restart the propagation delay.

The 30-minute bound is an operational ceiling, not a guarantee that every Quick Tunnel will resolve within that interval. On timeout, the workflow fails closed and does not publish a URL. For a stable hostname, use the existing-domain named Tunnel in `deployments/cloudflare/README.md`.

## Desktop launcher defects and corrections

1. **Premature publication.** The original desktop launcher published a hostname before public DNS and the controller's HTTPS health route were verified. The corrected workflow waits for public health success before publishing the URL.
2. **URL file escaping regression.** A shell format string used two backslashes before `n` (`printf '%s\\n'`). Bash therefore wrote the literal characters `\\n` after the hostname. The read-back value was not the hostname. The current workflow uses the single-backslash newline format `printf '%s\n'` and validates the saved URL round-trip before attempting public access.
3. **Credential handoff.** The password is encrypted using an RSA public key embedded in the workflow. The private key used to decrypt the run artifact must be the matching key pair and must stay outside the repository and public logs. Never replace only the public key.
4. **Run lifetime.** The live-demo workflow uses a single concurrency group with `cancel-in-progress: true`, so a deliberate replacement run supersedes an older tunnel instead of leaving multiple temporary sessions active. Avoid pushing additional workflow edits after the intended launch begins. A temporary URL is valid only while its own tunnel process remains alive.
5. **Final health check.** The runner verifies the exact URL read back from disk using `curl --ipv4` to the public HTTPS `/healthz` endpoint with the generated gateway credentials. The IPv4 flag is required because earlier MatrixFlow runner tests exposed unusable IPv6 routes. This request proves name resolution, the public HTTPS path and the protected application health response together. The URL is published only after that succeeds.

## Qualification checklist

- [ ] Application container and local `/healthz` pass.
- [ ] Nginx authentication returns the expected protected response on loopback.
- [ ] cloudflared reports a candidate URL and remains alive.
- [ ] The exact URL round-trips from `connection.txt` without extra characters.
- [ ] Public DNS resolves from the runner.
- [ ] Public IPv4 HTTPS request to `/healthz` succeeds with the generated credential.
- [ ] Encrypted connection artifact is uploaded only after verification.
- [ ] The gateway remains alive for the advertised demo window.
- [ ] Browser access is tested while the workflow is still running.

Record the run ID, URL issuance time, first successful DNS time, first successful HTTPS health time, and workflow shutdown time with each qualification.

## Temporary versus persistent deployment

Quick Tunnels are suitable for temporary demonstrations and short experiments only. They are not a stable service hostname and have no uptime guarantee.

For the approved persistent Service Desktop deployment, use the existing Cloudflare-managed domain with a **named Cloudflare Tunnel** and a Cloudflare Access application whose default policy is deny. The deployment guide is `deployments/cloudflare/README.md`. It requires the persistent controller host, the named tunnel credentials, and an Access policy. Those account-specific values are intentionally not committed to Git. Do not publish worker overlay ports, SSH, Ollama, or a generic proxy through this browser hostname.

## Scope distinction

The Cloudflare Worker + Durable Object binary relay prototype in `experiments/cloudflare_relay/` is a separate transport experiment. Its documentation identifies deployment and live runner validation as prerequisites. It is not the proven HTTP browser front door for this desktop demo.
