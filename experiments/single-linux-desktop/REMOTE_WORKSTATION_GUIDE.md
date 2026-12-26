# MatrixFlow Remote Linux Workstation

**Status:** Working prototype; browser desktop access was manually verified.

This feature gives MatrixFlow a disposable, single-machine Ubuntu workstation that can be opened from an ordinary web browser. It is useful as a remote terminal and GUI environment for installing tools, cloning repositories, testing Linux software, running CPU workloads and inspecting results without configuring a Linux machine locally.

It is deliberately a **single GitHub Actions runner**, not Kubernetes, a cluster, a VPS or an always-on server.

## Quick start

1. Open [MatrixFlow Single Linux Desktop](../../actions/workflows/matrixflow-single-linux-desktop.yml).
2. Choose **Run workflow** on the main branch.
3. Wait for the desktop installation, remote-display services and connection URL publication to complete.
4. Open the workflow run's **Summary** and select **Desktop address**.
5. If the desktop does not connect immediately, click **Connect** in noVNC.

The workflow is manual (workflow_dispatch); pushing code does not automatically start a desktop session.

## What is provisioned

The workflow currently uses a GitHub-hosted Ubuntu 24.04 runner and installs:

- XFCE desktop environment and XFCE Terminal
- Xvfb virtual display at 1600×900
- x11vnc, noVNC and websockify for browser-based keyboard/mouse access
- nginx as the local web entry point
- Git, curl, wget, Python 3, venv/pip, build-essential, zip/unzip
- htop, lshw, pciutils and common network utilities

The actual CPU, memory, root filesystem capacity and network interfaces are reported in the Actions job summary. These are the resources assigned to that GitHub runner; they are not the hardware in the user's own PC. A physical GPU is not guaranteed.

## How the connection works

The data path is:

~~~text
Your browser
    |
    | HTTPS (temporary public URL)
    v
Cloudflare Quick Tunnel
    |
    v
nginx on 127.0.0.1:8080
    |                         |
    | desktop page            | noVNC/websocket proxy
    v                         v
MatrixFlow toolbar         websockify 127.0.0.1:6080
                              |
                              v
                         x11vnc 127.0.0.1:5900
                              |
                              v
                         Xvfb display :99
                              |
                              v
                         XFCE Linux session
~~~

The VNC server and websockify listener bind to loopback. The Cloudflare tunnel is the external HTTPS entry point. This avoids directly exposing the VNC port, but it does **not** make the browser session authenticated.

## Terminal and administrator account

Open **Terminal** from the XFCE applications menu. The default runner account can use the installed tools and has the normal permissions provided to the Actions job.

An optional local account named **alex** can be provisioned with password-authenticated sudo:

1. Create a **new, unique** GitHub repository Actions secret named **ALEX_SUDO_PASSWORD**.
2. Use a strong password of at least 16 characters. Do not reuse a password previously shared in chat, in a repository, or on another service.
3. Start a **new** desktop workflow run. The account is created during provisioning; an already-running session is not changed retroactively.
4. In a terminal, switch to the account:

   ~~~bash
   su - alex
   ~~~

5. Run administrative commands with sudo, for example:

   ~~~bash
   sudo apt update
   sudo apt install -y tree
   ~~~

The workflow reads the password from GitHub Actions Secrets, does not put it in the repository, and does not print it in logs. The workflow checks that it is at least 16 characters and validates the sudoers file with visudo. If the secret is absent, the desktop still starts but the optional alex account is skipped. If the secret is too short, provisioning fails.

The account is local to that runner. Its home directory and installed software disappear when the job ends.

## Save work outside the temporary machine

Treat the runner as disposable. Do not rely on its filesystem surviving shutdown.

Before ending a session, preserve useful work by one or more of these methods:

- Commit and push source code or documentation to the appropriate GitHub repository.
- Upload outputs as GitHub Actions workflow artifacts.
- Copy files to another storage service using an approved workflow.
- Record exact commands, package versions, test results and hardware details in Markdown in the repository.

Do not place passwords, API keys, private keys, access tokens or other secrets in source files, terminal screenshots, logs or artifacts. Use GitHub Actions Secrets for workflow credentials.

## Shutdown and lifetime

Use the red **Shut down runner** button in the toolbar and confirm. It sends a local shutdown request; the workflow's keep-alive step detects it and exits. Cleanup then stops the tunnel and desktop processes.

If the browser is unavailable, cancel the workflow from its GitHub Actions run page.

The job has a configured maximum duration of 350 minutes. The public URL is temporary and only works while that runner and tunnel are alive. The connection URL artifact is retained for one day. This is not a persistent or always-on service; launch a new workflow run to obtain a new machine and URL.

## Security model and limitations

- **Anyone holding the URL can control the desktop.** There is no browser login or password by design. Treat the URL like a bearer credential: keep it private, do not post it in public issues or logs, and shut the runner down when finished.
- The optional alex sudo password protects sudo operations; it does not add a login prompt to the browser desktop.
- The runner is a temporary hosted virtual machine with outbound internet access subject to GitHub's runner and network policies.
- The machine is not guaranteed to have a GPU, persistent disk, fixed IP address, or guaranteed capacity.
- GitHub-hosted runner availability, quotas and job time limits apply.
- Do not use this setup to host sensitive services or store important data.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No connection URL | Wait for **Open temporary HTTPS remote connection** and **Publish connection URL** to complete; inspect their logs. |
| Browser shows 502 / cannot connect | Inspect the Cloudflare tunnel, nginx and websockify step logs. |
| noVNC page opens but desktop is disconnected | Click **Connect**; inspect x11vnc and websockify logs. |
| Black desktop | Inspect Xvfb and XFCE startup logs; retry if the desktop session failed to start. |
| alex account is missing | Confirm **ALEX_SUDO_PASSWORD** exists as an Actions repository secret, then launch a fresh run. |
| Sudo rejects the password | Check that the secret was entered correctly and meets the 16-character minimum; recreate the secret with a new unique password and launch a fresh run. |
| Shutdown button fails | Cancel the workflow manually from the Actions run page. |

## Implementation files

- Workflow: [matrixflow-single-linux-desktop.yml](../../.github/workflows/matrixflow-single-linux-desktop.yml)
- Feature overview: [README.md](README.md)
- Actions launcher: [MatrixFlow Single Linux Desktop](../../actions/workflows/matrixflow-single-linux-desktop.yml)

## Verified milestone

The browser-based desktop was opened successfully by the project owner. The implementation includes the XFCE desktop, browser-based noVNC access, temporary HTTPS tunnel, workflow summary/artifact connection handoff and toolbar shutdown request. The optional sudo account is provisioned only when the repository secret is configured for a fresh run.

This is a working remote-workstation prototype. It is not yet a persistent remote server, and each run should be treated as a clean, temporary machine.
