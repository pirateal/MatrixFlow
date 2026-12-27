# MatrixFlow Ubuntu Cloud Desktop

This is the supported-host deployment path for the MatrixFlow XFCE browser desktop.
GitHub Actions is used to validate and package the deployment; the long-running
desktop and Cloudflare tunnel run on an Ubuntu VM you own or are authorized to use.

## Architecture

```
Browser
  | HTTPS + Cloudflare Access identity check
Cloudflare edge
  | outbound tunnel (cloudflared)
Ubuntu 24.04 VM
  | nginx on 127.0.0.1:8080
  | noVNC/websockify on 127.0.0.1:6080
  | VNC on 127.0.0.1:5900 (password protected, localhost only)
  | XFCE on Xvfb :99
```

No VNC, websockify, or nginx listener is exposed on the VM's public interface.
The Cloudflare tunnel is outbound. Do not publish the hostname until the
Cloudflare Access application has an allow policy for your identity.

## 1. Create the VM

Use an Ubuntu Server 24.04 x86-64 VM with at least 2 vCPU, 4 GiB RAM, and 20 GiB
disk for a basic desktop. A larger VM is recommended for development tools.
Keep SSH restricted to your own IP or use your provider's secure console.
Do not expose ports 5900, 6080, or 8080 to the public internet.

## 2. Create the Cloudflare tunnel

In the Cloudflare Zero Trust dashboard:
1. Create a remotely-managed tunnel.
2. Copy its connector token. Treat it as a password; do not commit it.
3. Add a public hostname (for example, a hostname under a domain you control)
   with service `http://localhost:8080`.
4. Create a Cloudflare Access self-hosted application for that hostname.
5. Add an allow policy restricted to your login identity (and MFA if available).

Do not share the hostname until the Access policy is active.

## 3. Install the desktop

Copy `setup-ubuntu-cloud-desktop.sh` to the VM. Run it from a root shell
with two environment variables. Use a unique 8-character VNC password and keep it private (the classic VNC password protocol uses only eight characters):

```bash
sudo -i
export CLOUDFLARE_TUNNEL_TOKEN='paste-token-here'
export MATRIXFLOW_VNC_PASSWORD='8-character-unique'
bash setup-ubuntu-cloud-desktop.sh
```

The script installs XFCE, Xvfb, password-protected localhost-only VNC,
noVNC/websockify, nginx, and the Cloudflare connector. It creates a non-sudo
`matrixflow` desktop account. The tunnel token is installed as a system
service and is not written into this repository.

## 4. Verify

```bash
systemctl --no-pager --full status cloudflared matrixflow-xvfb matrixflow-xfce matrixflow-vnc matrixflow-websockify nginx
curl -fsS http://127.0.0.1:8080/health
```

Expected health response: `matrixflow-desktop-ok`. Then open the protected
Cloudflare hostname and enter the VNC password in noVNC.

## 5. Persistence and shutdown

The VM is persistent; stop or destroy it through its cloud provider when not
needed to control costs. Back up the MatrixFlow home directory and application
state using the existing TapeDrive scripts in
`experiments/single-linux-desktop/`. Do not back up tunnel tokens or VNC
passwords into an unencrypted archive or Git.

## Security notes

- Cloudflare Access is the outer identity gate; VNC password is a second gate.
- All VNC and web proxy listeners bind to loopback only.
- Use a unique VNC password; do not reuse an account password.
- Keep the Cloudflare tunnel token in the VM's secret handling path only.
- This script is for an Ubuntu VM you control, not a GitHub-hosted Actions runner.
- The Actions workflow validates shell syntax and key security properties; it
  does not provision infrastructure or create a live tunnel.
