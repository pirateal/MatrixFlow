# MatrixFlow Geographic Runner Discovery and Tunnel Qualification

**Branch:** `matrixflow-geographic-runner-discovery-v1`  
**Workflow:** `.github/workflows/matrixflow-geographic-runner-discovery.yml`

## Purpose

Measure the actual public egress geography of independent GitHub-hosted Ubuntu
x86-64 and ARM64 runners, then qualify the existing MatrixFlow authenticated
reverse-link and MuxTunnel transport between them.

This is a discovery experiment, not a claim that standard GitHub-hosted runners
can be assigned a requested country. The workflow does not set a region because
the standard `runs-on: ubuntu-24.04` and `ubuntu-24.04-arm` labels do not expose
a country/region selector.

## What runs

- One Ubuntu x86-64 controller.
- Four independent Ubuntu x86-64 workers.
- Four independent Ubuntu ARM64 workers.
- Public-IP geolocation is sampled on each runner through ipinfo.io, with
  ipwho.is as a fallback.
- The controller exposes its existing MatrixFlow reverse-link endpoint through
  a temporary Cloudflare Quick Tunnel.
- Workers authenticate using the existing GitHub-run identity/HMAC flow and
  pinned inner TLS, then exchange bounded control messages over MuxTunnel.
- The existing eight-worker pool manager runs FP4 tasks, injects one worker
  loss, and checks lease recovery, standby promotion and exact SHA-256 results.
- Location and hardware inventory are uploaded as separate workflow artifacts.

## What counts as a successful result

1. Eight distinct worker identities register.
2. Each worker's public IP and country are recorded, where the geolocation
   provider can resolve them.
3. The controller reports the existing eight-worker failover PASS marker.
4. All FP4 task output digests match the controller's expected values.
5. Worker/controller logs and location JSON are retained as artifacts.

A successful MuxTunnel run proves that geographically sampled hosted runners
can communicate through the existing authenticated tunnel. It does not prove
that the workers were in eight different countries: the actual geolocation
records determine that.

## Geographic control limits

GitHub's standard hosted runner labels do not let a workflow request a
specific country. GitHub-hosted larger runners with Azure private networking
can be placed in the Azure region of a connected subnet, but larger runners
are restricted to GitHub Team/Enterprise organizations and Azure networking
requires additional Azure infrastructure. See:

- https://docs.github.com/en/actions/concepts/runners/larger-runners
- https://docs.github.com/en/organizations/managing-organization-settings/about-azure-private-networking-for-github-hosted-runners-in-your-organization

The supported GitHub.com Azure private-network regions include Australia East,
Brazil South, Canada Central/East, multiple US regions, East Asia, France
Central, Japan West, Korea Central, Norway East, Southeast Asia, South India,
Sweden Central, Switzerland North and UK South/West. The list is subject to
GitHub's documentation and product changes.

## GeoSwitch map data

Only locations with a recorded public IP, country and successful tunnel
qualification should be marked as verified gateways. A runner's IP geolocation
is an approximate network egress location, not GPS-grade physical location.
Standard Actions runners are ephemeral and must not be advertised as permanent
VPN exits. A future GeoSwitch gateway requires a continuously available,
authorized host, an explicit egress policy, WireGuard or another real VPN
protocol, DNS/IPv6 leak protection, and a kill switch.

## Security boundaries

- Reuses MatrixFlow's existing reverse-link, HMAC/GitHub run authentication,
  pinned inner TLS, MuxTunnel, worker identity binding and task policy.
- Cloudflare Quick Tunnel is temporary reachability ingress only.
- No arbitrary TCP proxy, remote shell, or unrestricted internet gateway is
  introduced.
- The workflow uses short-lived GitHub Actions runner credentials and artifacts.
- The experiment does not install a VPN, change a runner's default route, or
  route general internet traffic through workers.
