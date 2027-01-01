# MatrixFlow Ubuntu Operator Workspace

## What it is

The workspace launches a temporary Ubuntu 24.04 XFCE desktop on the same GitHub-hosted runner as the Swarm Deck controller. It includes xfce4-terminal, opens in the checked-out MatrixFlow repository, and runs as the temporary Linux account `alex` with passwordless sudo.

This is a real desktop and terminal for inspecting the controller checkout, running tests, using Python and preparing changes. It is not a shell on each worker runner. Work for the worker pool is dispatched through the task API and existing authenticated reverse-link/MuxTunnel transport.

## Enable and connect

No repository secret is required to start the desktop.

1. Dispatch the **MatrixFlow Swarm Deck — Community Preview** workflow on `matrixflow-swarm-deck-v3`.
2. Open that run's **Summary** tab.
3. Under **MatrixFlow Swarm Deck — operator access**, open the **Ubuntu desktop** URL.
4. The page opens directly in noVNC. There is no browser username or password prompt. NoVNC should connect automatically; if it shows a Connect button, select it.
5. The Linux desktop session runs as `alex`. Open the terminal; `sudo` is available without a password.

The desktop uses a separate temporary Cloudflare Quick Tunnel. Its random HTTPS URL is a bearer credential: anyone who obtains the URL can control the desktop as `alex` and use sudo. Keep the URL private; do not post it in issues, chat, screenshots or public logs. Cancelling the workflow or allowing the runner to stop immediately ends access. The address changes on every run.

## Operator task API

The external task API remains separately protected by the repository Actions secret `SWARM_OPERATOR_TOKEN`. The desktop does not use that secret. Without the secret, the public dashboard remains read-only and the operator task API stays disabled, but the desktop can still run.

Generate the API token locally and add it under **Settings → Secrets and variables → Actions**. Never paste it into chat, issue comments, commits or workflow logs.

## Isolation and boundaries

- Xvfb hosts the desktop display.
- XFCE and xfce4-terminal run as the temporary `alex` account on the controller runner.
- `alex` has passwordless sudo for this disposable runner.
- The MatrixFlow checkout is writable by `alex`.
- x11vnc and websockify bind to `127.0.0.1` only; Cloudflare exposes the noVNC web endpoint over HTTPS.
- The random tunnel URL is the only desktop access gate. This is convenient bearer-link access, not identity-based authentication or a multi-user security boundary.
- The public status dashboard does not expose shell, SSH, VNC or worker RPC.
- The desktop session is disposable. Files not committed or otherwise exported disappear with the runner.
- Do not sign in to sensitive personal accounts or place long-lived credentials on this temporary machine.

## Suggested first commands

```bash
whoami
pwd
git status --short --branch
python --version
python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
sudo -n true
```

Use the Task Control page or authenticated HTTP API when you want work executed by the worker pool. Do not use the controller terminal as a substitute for authenticated worker RPC.
