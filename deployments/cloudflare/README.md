# Existing-domain Cloudflare deployment

This deployment exposes only the browser desktop gateway on a named Cloudflare Tunnel. It does not expose worker overlay addresses, SSH, raw Ollama, arbitrary TCP forwarding or a generic proxy.

## Prerequisites

1. A persistent Ubuntu controller host with Docker Compose.
2. The local desktop stack is running and healthy at `http://127.0.0.1:8080`.
3. An existing domain managed by the user's Cloudflare account.
4. A named Cloudflare Tunnel and its credentials JSON.
5. A Cloudflare Access self-hosted application for the exact desktop hostname.

## Required Access policy

Before creating or enabling the public DNS route:

- Create a Cloudflare Access application for `desktop.YOUR_EXISTING_DOMAIN`.
- Configure the approved identity provider.
- Add an allow policy for the operator identity/identities.
- Set the default outcome to deny.
- Test an unauthenticated browser and verify it is denied.
- Test an authorised operator browser and verify login is still required by the MatrixFlow application.

Cloudflare Access is an additional edge gate, not a replacement for MatrixFlow's own operator session and CSRF checks.

## Install the named tunnel

Install the official `cloudflared` package on the controller host. Create a dedicated service account and credentials directory:

```bash
sudo useradd --system --home-dir /var/lib/cloudflared --create-home --shell /usr/sbin/nologin cloudflared
sudo install -d -o cloudflared -g cloudflared -m 0750 /etc/cloudflared
```

Copy the named tunnel credentials JSON into `/etc/cloudflared/` and set ownership to the service account with mode 0600. Copy `config.yml.example` to `/etc/cloudflared/config.yml`, then replace the tunnel UUID and hostname.

Install the service unit:

```bash
sudo install -m 0644 systemd/matrixflow-cloudflared.service /etc/systemd/system/matrixflow-cloudflared.service
sudo systemctl daemon-reload
sudo systemctl enable --now matrixflow-cloudflared
sudo systemctl status matrixflow-cloudflared
```

Create the DNS route for the exact hostname only after the Access application and deny-by-default policy are active.

## Boundaries and limitations

- The tunnel targets only the local Nginx desktop gateway on port 8080.
- Cloudflare Tunnel does not carry MatrixFlow worker Mux/TUN connections.
- Workers must use a private HTTPS controller origin until the Mux/TUN adapter is integrated.
- Do not create public DNS records for worker ports, Ollama or the controller's internal fabric.
- The existing domain name, tunnel UUID, credentials and Access identity policy are intentionally not stored in Git.
- The tunnel has not been activated by this repository change; operator account configuration and host credentials are required.
