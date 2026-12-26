# MatrixFlow TapeDrive — Persistent Linux Workstation

**Status:** Artifact-backed persistence prototype with desktop-folder and package-manifest restoration.

## Goal

Rebuild a useful browser-accessible XFCE desktop on a fresh GitHub-hosted Ubuntu runner. The original workflow remains the fallback at .github/workflows/matrixflow-single-linux-desktop.yml.

## What is preserved

The tape archives useful state for the dedicated desktop user, alex:
- workspace projects and working files
- Desktop, Documents, Downloads, Pictures, Videos, Public and Templates folders
- XFCE, terminal and Thunar preferences
- selected OpenCode configuration, excluding authentication
- shell startup configuration and local command scripts
- additional manually installed apt packages, compared with the base workstation package list
- Python requirements from the standard MatrixFlow virtual environment and alex's user Python site

Credentials, SSH keys, browser profiles/cookies and caches are deliberately excluded. The archive is checksummed and the restore step fails rather than silently continuing if a tape or checksum is missing or invalid.

## Package persistence

This is a reproducible package restore, not a full disk image:
- Base OS/desktop packages are installed by setup-workstation.sh on every boot.
- Additional apt packages installed during a session are recorded from apt's manually-installed package list and reinstalled on the next boot.
- Python packages in /home/alex/.venvs/matrixflow are saved with pip freeze and reinstalled into that virtual environment.
- Python packages installed into alex's user site are separately recorded and restored.
- Packages installed by other managers (for example, custom source builds, downloaded standalone binaries, Conda environments, npm globals, or manually edited system files) are not automatically guaranteed. Add those to workspace install scripts or a future package-manifest adapter.

For reliable project environments, use the persistent workspace and the pre-created MatrixFlow virtual environment:
`source ~/.venvs/matrixflow/bin/activate`
`python -m pip install <package>`

## Lifecycle

1. Start a fresh Ubuntu 24.04 runner.
2. Install the base desktop, Chrome, development tools and OpenCode.
3. Find the latest successful run of this workflow and download its newest unexpired tape artifact.
4. Verify and restore the archive, user folders and supported package manifests.
5. Start XFCE, VNC and the temporary HTTPS tunnel.
6. On shutdown, create a new tape and upload it as a 30-day artifact.

The first run starts clean. Subsequent runs restore the most recent successful tape. The workflow must complete the save/upload stage before a new run can restore that snapshot.

## Using the workstation

- Use `~/workspace` for projects and source code.
- Desktop files and common user folders are also included in the tape.
- Open Applications → Internet → Google Chrome.
- Run `opencode` in a terminal. The CLI is installed system-wide.
- OpenCode provider sign-in is deliberately excluded. Reconnect with `/connect`; credentials must not be backed up.

## Persistence limits

GitHub Actions artifacts are temporary storage, not a permanent disk. The tape is retained for up to 90 days (subject to repository artifact-retention policy). Apt package names are replayed from the saved manifest, but exact apt package versions and general system-wide OS upgrades are not yet guaranteed. Python packages are restored from the MatrixFlow virtual-environment freeze; packages installed through other managers or directly into system Python are not guaranteed. A future external storage adapter can provide longer-lived backups. This is not a whole Linux disk image: the runner kernel, base image and hardware are recreated each run.

## Security

The browser URL is an unauthenticated bearer secret: anyone who obtains it can control the desktop. Keep it private and shut down when finished. Never include API keys, provider credentials, SSH keys or browser sessions in the tape.

## Files

- Workflow: .github/workflows/matrixflow-persistent-linux-desktop.yml
- Setup: setup-workstation.sh
- Restore: tape-restore.sh
- Save: tape-save.sh
- Diagnostics: gpu-diagnostics.sh
- Original fallback: .github/workflows/matrixflow-single-linux-desktop.yml
- Accelerator direction: MATRIXFLOW_ACCELERATOR_PATH.md


## Single-file LTO-style TapeDrive utility

The new `matrixflow_tapedrive.py` is a standalone Python program for full-root backup, integrity verification and staged restore:

- [matrixflow_tapedrive.py](matrixflow_tapedrive.py)
- `backup`: creates one portable `.mftape` bundle with a compressed filesystem payload, JSON catalog and SHA-256 checksum.
- `verify`: validates the payload checksum and checks catalog entries against the archive.
- `restore`: extracts into a separate, empty staging directory; it refuses dangerous live-root targets.

Example:

```bash
sudo python3 matrixflow_tapedrive.py backup --output /backup/matrixflow-server.mftape
python3 matrixflow_tapedrive.py verify /backup/matrixflow-server.mftape
sudo python3 matrixflow_tapedrive.py restore /backup/matrixflow-server.mftape --target /mnt/matrixflow-recovery
```

This is the first full-backup format, inspired by LTO tape catalogs and verification. It is not yet a streaming tape changer, incremental media set or bootable disk image. Keep the archive outside the repository (for example as a GitHub Actions artifact/release or object-storage object); committing large changing binary archives to Git history is unsuitable. The desktop workflow now runs a synthetic backup/verify/restore self-test before launching the desktop. A successful workflow run will validate the archive program, not prove a complete live-server disaster recovery.
