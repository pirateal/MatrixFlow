# MatrixFlow Browser Lite + Remote Desktop

This branch keeps the browser responsiveness baseline lightweight and adds an **on-demand, temporary XFCE desktop** for NoMachine access.

## What it does

- GitHub-hosted Ubuntu 24.04 runner.
- XFCE desktop and NoMachine Personal Edition.
- Private network access through Tailscale; no public NoMachine port is opened.
- 45-minute maximum session; the runner is destroyed when the job ends.
- No tape backup, persistent disk, background service, or GPU allocation.

**Important:** GitHub-hosted runners are temporary CPU virtual machines. This does not expose your Windows/Mac GPU to Linux applications. Your local GPU can decode/render the incoming desktop stream, but 3D applications inside GitHub still use the runner's available graphics capabilities (normally software rendering).

## One-time setup

In the repository, open **Settings → Secrets and variables → Actions → New repository secret** and add:

1. `TS_AUTHKEY`: a Tailscale auth key for your tailnet. Use a short-lived/ephemeral key if possible. Do not put the key in source code or workflow inputs.
2. `DESKTOP_PASSWORD`: a strong, unique password for the temporary Linux `alex` account. Do not use a password posted in a chat or reused elsewhere.

The workflow uses the official NoMachine Personal Edition DEB package (version 10.3.10_1) and verifies its published MD5 checksum before installation. NoMachine download page: https://download.nomachine.com/download/?id=43&platform=linux

## Start a session

1. Open **Actions → MatrixFlow NoMachine Linux Desktop**.
2. Choose **Run workflow** on branch `browser-lite-v1`.
3. Open the running job and find the **Connection details** step.
4. On Windows or macOS, install NoMachine Player from https://www.nomachine.com/download.
5. Create an NX connection to the Tailscale IP shown in the log, port `4000`.
6. Sign in as user `alex` with the `DESKTOP_PASSWORD` secret.

Both devices must be connected to the same Tailscale network. The runner will stop automatically after 45 minutes. Starting a replacement run cancels the previous run in this concurrency group.

## Safety and limitations

- Never publish the Tailscale auth key or desktop password.
- NoMachine is reachable only over the private Tailscale network.
- GitHub runner IPs and machine state are temporary.
- Do not use this as a permanent server or store important files on the runner.
- The first live run is an integration test; if NoMachine does not create a usable XFCE virtual session on the hosted runner, we will inspect the job logs and adjust rather than claim it works.
- The existing Browser Lite HTTP tests remain separate and lightweight.
