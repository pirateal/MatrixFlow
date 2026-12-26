# MatrixFlow TapeDrive — Persistent Linux Workstation

**Status:** Initial artifact-backed persistence prototype.

## Goal

Keep the working browser-accessible XFCE desktop, but restore useful state on a fresh GitHub-hosted Ubuntu runner. The original workflow remains the fallback at .github/workflows/matrixflow-single-linux-desktop.yml.

## What is preserved

The compressed matrixflow-workstation-tape.tar.gz contains a whitelist of useful state under /home/alex:
- workspace/ projects and working files
- selected XFCE, terminal and Thunar preferences for both alex and the active desktop account (normally runner)
- selected OpenCode configuration, excluding authentication
- shell startup configuration
- a list of extra manually installed apt packages
- optional Python requirements from /home/alex/.venvs/matrixflow

Credentials, SSH keys, browser profiles/cookies and caches are excluded. The active desktop account's settings are stored under its own home directory in the archive, while the shared project workspace is stored under /home/alex. A SHA-256 checksum is verified before extraction.

## Lifecycle

1. Start a fresh Ubuntu 24.04 runner.
2. Install the desktop, Chrome, development tools and OpenCode.
3. Find the latest successful run of this workflow.
4. Download its newest unexpired matrixflow-workstation-tape artifact.
5. Verify and restore the archive and extra apt packages.
6. Start the desktop and temporary HTTPS tunnel.
7. On shutdown, create a new tape and upload it as a 30-day artifact.

The first run has no tape and starts clean.

## Using the workstation

- Open **Applications → Internet → Google Chrome** to launch the installed browser.
- A new terminal opens in the shared workspace at ~/workspace.
- The workspace is shared between the desktop runner account and alex, so files created by either account can be backed up.
- Run opencode in the terminal. To use the alex account and its home configuration, enter it with sudo -iu alex.
- OpenCode provider sign-in is deliberately not included in the tape. Reconnect with /connect after a fresh runner starts; API keys and credentials must not be backed up into the archive.

## Persistence limitation

GitHub Actions artifacts survive across runs for their retention period, but are not permanent disks. This prototype retains the tape for 30 days. A future Google Drive adapter can provide a longer-lived tape library using OAuth credentials stored only in GitHub Actions Secrets.

This is a portable application/workspace backup, not a whole Linux disk image. A new runner still receives a new kernel, base image and hardware.

## OpenCode and browser

OpenCode CLI is installed with the official Linux installer for the runner desktop account and alex. Google Chrome Stable is installed as a real desktop browser to avoid relying on snap wrappers. GPU browser acceleration is not assumed.

Official installation guide: https://opencode.ai/docs/

## GPU interrogation

gpu-diagnostics.sh records PCI display/accelerator devices, kernel drivers, NVIDIA device nodes, nvidia-smi, CUDA compiler/runtime presence, OpenGL renderer, PyTorch CUDA availability and CuPy device count when those libraries exist.

CPU fallback is not GPU success. Standard GitHub-hosted Ubuntu runners do not guarantee a physical GPU. Actual CUDA testing requires a GPU-enabled runner or another GPU host.

## Files

- Workflow: .github/workflows/matrixflow-persistent-linux-desktop.yml
- Setup: setup-workstation.sh
- Restore: tape-restore.sh
- Save: tape-save.sh
- Diagnostics: gpu-diagnostics.sh
- Original fallback: .github/workflows/matrixflow-single-linux-desktop.yml

## MatrixFlow accelerator direction

See [MATRIXFLOW_ACCELERATOR_PATH.md](MATRIXFLOW_ACCELERATOR_PATH.md) for a staged design of a CPU-first MatrixFlow tile engine with an optional CUDA backend and a future FPGA/RTL path. This is a software/hardware architecture proposal, not a claim that a physical GPU has been created.

## Permission and startup checks

The workflow checks shell syntax, confirms OpenCode runs as both users, verifies alex can use sudo without prompting, and tests that both runner and alex can write to the shared workspace after tape restoration. A Chrome desktop shortcut is created explicitly.

## Security

The browser URL is a bearer credential: anyone who obtains it can control the desktop. Keep it private and shut down when finished. Never include API keys, provider credentials, SSH keys or browser sessions in the tape.
