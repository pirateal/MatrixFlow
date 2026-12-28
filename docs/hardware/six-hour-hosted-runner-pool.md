# MatrixFlow six-hour GitHub-hosted runner pool

## Operating model

GitHub-hosted runner VMs remain allocated while their job is running. GitHub sets a six-hour maximum for each standard hosted job, and decommissions the VM when the job ends. MatrixFlow uses a worker process that polls the network bus and collects measurements for 345 minutes (5 hours 45 minutes), then lets the next scheduled cycle acquire a fresh VM. The workflow job timeout is 355 minutes.

Six long-running profiles are included:
- Ubuntu x86-64 standard
- Ubuntu ARM64 standard
- Windows x86-64
- Windows ARM64
- macOS Apple Silicon
- macOS Intel

The Ubuntu Slim runner is a special case: GitHub documents a 15-minute job timeout for this container-based runner. It therefore has a separate 10-minute worker cycle scheduled every 10 minutes, rather than a six-hour job.

## Inter-runner communication

Workers publish synthetic 1 KiB packets with sequence numbers and SHA-256 digests to public issue #526. Other workers poll the same issue, verify payload length and hash, and record peer acknowledgements. All workers use the stable session ID matrixflow-hosted-pool-v1, so the short Ubuntu Slim cycles can exchange packets with the longer-lived jobs. Stale comments older than four minutes are ignored.

This is a GitHub API control-plane relay, not direct TCP/UDP connectivity. The next networking experiment is a secure reverse tunnel or rendezvous path so runner VMs can establish actual application connections.

Issue #526 is public. Packets are synthetic only; do not send secrets, credentials or private data.

## Data collection

- Hardware probe at worker startup and every 15 minutes.
- Peer poll every 30–65 seconds.
- New synthetic 1 KiB packet every three minutes.
- Per-runner inventory, peer receipts and event logs uploaded as artifacts.
- Runner fingerprints and workflow run IDs are preserved for reproducibility.

## Triggering and continuity

- Main worker pool schedules every six hours.
- Ubuntu Slim worker schedules every ten minutes.
- Scheduled workflows run only from the repository default branch (main). These schedules become active after the workflows are merged to main.
- Push triggers on the research branch start test cycles while the implementation is being validated.
- GitHub schedule events may be delayed; near-continuous uptime is best-effort, not a hard guarantee.
- Every new hosted job receives a newly provisioned VM/container. It is not the same physical machine across cycles.

## Cost and policy

The repository is public. GitHub documents standard GitHub-hosted runner usage as free and unlimited for public repositories. The workflow uses standard hosted runners only; it does not create paid larger runners or cloud VMs.

The seven-profile pool is not seven dedicated bare-metal machines. CPU allocation, cache topology and VM host can vary between runs. Every job records its own fingerprint.
