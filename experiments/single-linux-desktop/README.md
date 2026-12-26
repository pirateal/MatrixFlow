# MatrixFlow Single Linux Desktop (GitHub CPU runner)

This experiment provisions one GitHub-hosted Ubuntu 24.04 runner as a browser-accessible XFCE desktop.

## Persistent workstation (TapeDrive v2)

A separate workflow now adds Chrome, the OpenCode terminal CLI, GPU/graphics diagnostics and a compressed workstation backup that can be restored on the next run.

- Launch: [MatrixFlow Persistent Linux Desktop](../../actions/workflows/matrixflow-persistent-linux-desktop.yml)
- Design and limitations: [TAPEDRIVE.md](TAPEDRIVE.md)
- Setup and backup scripts: setup-workstation.sh, tape-save.sh, tape-restore.sh, gpu-diagnostics.sh

The tape is currently stored as a GitHub Actions artifact for 30 days. The updated workflow installs OpenCode system-wide, adds a Chrome desktop shortcut, grants the disposable `alex` account passwordless sudo, and runs startup checks for CLI availability and shared-workspace permissions. It preserves the shared /home/alex/workspace, selected settings and additional apt package list; it is not a permanent disk image. Google Drive-backed long-term storage is a follow-on step. The original workflow below remains available as a fallback.

## What it provides

- XFCE graphical desktop at 1600x900.
- Browser-based keyboard and mouse interaction using noVNC.
- XFCE Terminal, Thunar file manager, Mousepad editor and XTerm.
- Git, curl, wget, Python 3, build tools, htop, lshw, pciutils and common network diagnostics.
- Access to the runner's assigned CPU, memory, temporary disk and outbound network.
- HTTPS access through a temporary Cloudflare Quick Tunnel.
- No login or password prompt.
- A **Shut down runner** button in the desktop toolbar that requests termination of the GitHub Actions job.

This is one machine, not Kubernetes and not a multi-runner cluster.

## Launch

1. Open [Actions → MatrixFlow Single Linux Desktop](../../actions/workflows/matrixflow-single-linux-desktop.yml).
2. Click **Run workflow** and select the `main` branch.
3. Wait for the job to reach Publish connection URL.
4. Open the run summary and click the **Desktop address**, or download the `matrixflow-desktop-connection` artifact and open `desktop-url.txt`.

No repository password secret is required.

## Use and shutdown

- The browser opens a small toolbar and the Linux desktop. Click **Connect** in noVNC if it does not connect automatically.
- Use the **Shut down runner** button in the toolbar and confirm. The workflow detects the request and ends the job, which stops the desktop and tunnel.
- You can also cancel the workflow from its GitHub Actions run page if the browser is unavailable.

## Important security and lifecycle notes

- There is deliberately **no login or password**. Anyone who obtains the temporary HTTPS address can access the desktop and its runner session. Keep the address private and do not post it publicly.
- The connection URL is temporary and valid only while the workflow runner and Cloudflare tunnel are alive. The artifact is retained for one day.
- The runner has outbound internet access subject to GitHub-hosted runner networking and service restrictions.
- The desktop exposes the runner's virtualized hardware, not the user's local PC hardware.
- No physical GPU is promised. The job reports the actual CPU, RAM, disk and network interfaces in its run summary.
- VNC and websockify bind to loopback only. The temporary Cloudflare tunnel is the public entry point.
- The GitHub-hosted VM is ephemeral. Files disappear when the job ends unless explicitly uploaded as workflow artifacts or committed to the repository.
- GitHub-hosted job duration is finite; this workflow is configured for a maximum of 350 minutes. It is not an always-on VPS.

## Troubleshooting

- Artifact not present: wait for the Publish connection URL step to complete.
- Browser shows 502 or cannot connect: inspect the VNC gateway and Cloudflare tunnel step logs.
- Desktop is black: inspect the Xvfb and XFCE startup logs in the job output; retry if XFCE failed to start.
- Shutdown button does not work: cancel the workflow manually from the Actions run page.


## Optional `alex` sudo administrator

The browser desktop remains passwordless. To add a separate Linux account named `alex` with password-authenticated sudo:

1. Generate a new, unique password (at least 16 characters). Do not reuse a password posted in a chat or elsewhere.
2. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.
3. Create a secret named `ALEX_SUDO_PASSWORD` containing that new password.
4. Start a new desktop workflow run.

The workflow creates the local `alex` account, adds it to the `sudo` group, and configures password-authenticated sudo. The password is not written to the repository or printed in workflow logs. If the secret is absent, the desktop still launches but the administrator account is skipped.

In a desktop terminal, switch to the account with `su - alex`, then use `sudo` for administrative commands. The GitHub-hosted VM is temporary; the account and its files disappear when the runner shuts down.

## Full workstation documentation

See [REMOTE_WORKSTATION_GUIDE.md](REMOTE_WORKSTATION_GUIDE.md) for the complete setup and operating guide, including the connection architecture, terminal and sudo usage, saving work, shutdown, security model, limitations and troubleshooting.
