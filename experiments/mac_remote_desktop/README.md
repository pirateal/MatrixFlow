# MatrixFlow Intel macOS Remote Desktop

This experiment provides a temporary browser-accessible graphical session on a native Intel GitHub-hosted macOS runner.

## Launch prerequisites

1. In the public repository `pirateal/MatrixFlow`, open **Settings → Secrets and variables → Actions**.
2. Add a repository secret named `MAC_DESKTOP_PASSWORD` with a strong password of at least 16 characters.
3. The secret is never committed and is not printed by the workflow.

## Launch

After the secret is configured, create or update `experiments/mac_remote_desktop/LAUNCH` on branch `runner-platform`. That marker triggers `.github/workflows/matrixflow-intel-mac-desktop.yml`.

## Connect

Open the HTTPS URL in the workflow run summary from a phone or computer.

- Browser HTTP authentication username: `matrixflow`
- Browser HTTP authentication password: the full `MAC_DESKTOP_PASSWORD` secret
- noVNC VNC password prompt: the first eight characters of that same secret

The Caddy authentication gateway protects both the web client and its WebSocket connection. The VNC server is only reached through localhost and the authenticated gateway. Cloudflare Quick Tunnel provides HTTPS without opening an inbound port or requiring a Cloudflare domain.

## Lifetime and limitations

The runner is ephemeral. The workflow is configured for a maximum session of about 5 hours 50 minutes; ending or cancelling the job tears down the desktop and tunnel. Files stored only on the runner disappear when the job ends. Do not use this as a persistent workstation or store sensitive data on it.

The workflow uses the GitHub-hosted `macos-26-intel` label (x86-64), not Apple Silicon. It does not modify `main`.
