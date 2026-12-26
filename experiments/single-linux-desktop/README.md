# MatrixFlow Single Linux Desktop (GitHub CPU runner)

This experiment provisions one GitHub-hosted Ubuntu 24.04 runner as a browser-accessible XFCE desktop.

## What it provides

- XFCE graphical desktop at 1600x900.
- Browser-based keyboard and mouse interaction using noVNC.
- XFCE Terminal, Thunar file manager, Mousepad editor and XTerm.
- Git, curl, wget, Python 3, build tools, htop, lshw, pciutils and common network diagnostics.
- Access to the runner's assigned CPU, memory, temporary disk and outbound network.
- HTTPS access through a temporary Cloudflare Quick Tunnel.

This is one machine, not Kubernetes and not a multi-runner cluster.

## One-time setup

1. Open Settings → Secrets and variables → Actions in this repository.
2. Select New repository secret.
3. Name it exactly REMOTE_DESKTOP_PASSWORD.
4. Set a strong password of at least 14 characters. Keep it private; the workflow uses it for HTTP Basic Authentication.
5. Open Actions → MatrixFlow Single Linux Desktop → Run workflow and choose branch matrixflow-single-linux-desktop-v1.

The workflow refuses to start the desktop if the secret is missing or too short. It does not put the password in the connection artifact or job summary.

## Connect

1. Wait for the job to reach Publish connection URL.
2. Open the run's Artifacts section and download matrixflow-desktop-connection.
3. Open desktop-url.txt and visit that HTTPS URL.
4. At the browser authentication prompt, enter username matrixflow and the password you configured as REMOTE_DESKTOP_PASSWORD.
5. The noVNC page opens. Click Connect if it does not connect automatically. The desktop supports mouse and keyboard input.

The connection URL is temporary and valid only while the workflow runner and Cloudflare tunnel are alive. The artifact is retained for one day.

## Network and hardware boundaries

- The runner has outbound internet access subject to GitHub-hosted runner networking and service restrictions.
- The desktop exposes the runner's own virtualized hardware, not the user's local PC hardware.
- No physical GPU is promised. The job reports the actual CPU, RAM, disk and network interfaces in its run summary.
- VNC and websockify bind to loopback only. nginx is the only service exposed through the tunnel and enforces HTTP Basic Authentication, including on the websocket endpoint.
- The password is stored as a GitHub Actions repository secret and is not written into the artifact.
- The GitHub-hosted VM is ephemeral. Files disappear when the job ends unless explicitly uploaded as workflow artifacts or committed to the repository.
- GitHub-hosted job duration is finite; this workflow is configured for a maximum of 350 minutes. Cancelling the run immediately disconnects the desktop.

## Stop

Cancel the workflow run from the GitHub Actions run page. This stops the desktop and tunnel.

## Troubleshooting

- Workflow fails at the password check: create the repository secret REMOTE_DESKTOP_PASSWORD (14+ characters), then rerun.
- Artifact not present: wait for the Publish connection URL step to complete.
- Browser shows 502 or cannot connect: inspect the VNC gateway and Cloudflare tunnel step logs.
- Desktop is black: inspect the Xvfb and XFCE startup logs in the job output; retry if XFCE failed to start.

This is a remote desktop session on a temporary CI runner, not a supported always-on VPS or production remote-access host.
