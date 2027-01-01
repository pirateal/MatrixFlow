# MatrixFlow Ubuntu Operator Workspace

## What it is

The optional operator workspace launches a temporary Ubuntu 24.04 XFCE desktop on the same GitHub-hosted runner as the Swarm Deck controller. It includes xfce4-terminal and opens a terminal in the checked-out MatrixFlow repository.

This provides a real Linux desktop and terminal for inspecting the controller checkout, running tests, using Python and preparing changes. It is not a shell on each worker runner. Work for the worker pool is dispatched through the task API and existing authenticated reverse-link/MuxTunnel transport.

## Enable the workspace

1. Generate a token locally, for example:

   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```

2. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.
3. Name it `SWARM_OPERATOR_TOKEN` and paste the generated value into the secret field.
4. The supported token format is 32–128 characters using letters, digits, underscore and hyphen.
5. Push or dispatch the `matrixflow-swarm-deck-v3` preview workflow.

Do not paste the token into ChatGPT, an issue comment, a commit, a workflow variable or a public log. The repository is public, so credentials are never printed by the workflow.

## Connect

The current workflow run summary contains the temporary desktop URL. Open `/vnc.html` in a browser. When prompted for HTTP Basic credentials, use:

- Username: `matrixflow`
- Password: the value stored in `SWARM_OPERATOR_TOKEN`

The same secret is the Bearer token for the operator task API. The desktop URL is temporary and changes between runs. Do not assume it survives workflow cancellation or the preview window.

## Isolation and boundaries

- Xvfb hosts the desktop display.
- XFCE and xfce4-terminal run on the controller runner.
- x11vnc binds to `127.0.0.1` only.
- websockify binds to `127.0.0.1` only and requires HTTP Basic authentication for static content and WebSocket connections.
- Cloudflare exposes only the authenticated noVNC web endpoint over HTTPS.
- The public status dashboard does not expose shell, SSH, VNC or worker RPC.
- The desktop session is disposable. Files not committed or otherwise exported disappear with the runner.
- The workspace is a shared controller-runner context, not a hardened multi-tenant machine. Keep credentials out of terminal history and logs.

## Suggested first commands

```bash
pwd
git status --short --branch
python --version
python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

Use the Task Control page or authenticated HTTP API when you want work executed by the worker pool. Do not use the controller terminal as a substitute for authenticated worker RPC.
