# MatrixFlow Browser Lite

A minimal browser responsiveness baseline for the GitHub-hosted Linux CPU runner.

## Design goals

- Let the user's own browser render the interface.
- Keep the Linux service lightweight: Python standard library only.
- No XFCE, VNC, remote Chromium, FFmpeg, media processing, backups, or long-running desktop workflow.
- Expose simple health and ping endpoints so we can measure request latency.
- Keep GitHub Actions jobs finite and cancellable through workflow concurrency.

## Run locally

```bash
cd experiments/browser-lite
python3 server.py
```

Open `http://localhost:8080`. The dashboard measures browser-to-service HTTP round-trip time and browser animation-frame intervals.

## GitHub CPU test

The workflow runs unit tests and a short HTTP smoke test on `ubuntu-24.04`. It installs no packages and uploads no artifacts.

## Important limitation

This is a baseline service, not a remote desktop or a persistent public server. GitHub-hosted runners are temporary. For an always-on service, use a machine you control or a self-hosted runner. Audio/video and WebRTC are intentionally deferred until the basic latency measurements are working.
