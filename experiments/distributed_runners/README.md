# MatrixFlow rotating runner cluster experiment

This directory contains the first safe preflight for a four-runner compute fabric.

## What this prototype does

- Starts four independent GitHub-hosted Ubuntu runners in parallel.
- Gives each job a stable logical node number (1–4) for that workflow run.
- Records periodic heartbeats and basic CPU, memory, OS, and runner metadata.
- Installs K3s on each runner and runs a small local Kubernetes deployment smoke test.
- Uploads one report per runner; a coordinator job checks that all four reports arrived.

## Verified preflight result

Workflow run [51969698004](https://github.com/pirateal/MatrixFlow/actions/runs/51969698004) completed successfully. All four runner jobs passed their heartbeat and local K3s smoke-test steps. The coordinator downloaded four reports, confirmed node IDs 1, 2, 3, and 4, and reported four CPU cores per runner. This is a successful four-runner launch and local-cluster validation.

## Important: this is not yet one four-machine Kubernetes cluster

GitHub-hosted runners are separate ephemeral virtual machines. A K3s server installed in each job is a separate single-node cluster. GitHub-hosted runners do not provide stable private addresses or an inbound network that lets the other jobs simply join them.

A real shared cluster needs a reachable network relay or a supported private overlay, stable node identity, secure credentials, and persistent control-plane state. The next stage should prove a bidirectional TCP relay between four jobs before attempting multi-host K3s membership. In particular, test outbound reachability, round-trip latency, reconnect behavior, and message integrity before introducing Kubernetes membership.

## Run the preflight

1. Open **Actions** in the MatrixFlow repository.
2. Select **MatrixFlow Four-Runner K3s Preflight**.
3. Choose a short runtime (start with 1 or 2 minutes).
4. Select **Run workflow**.
5. Inspect all four node jobs and the coordinator summary.

The workflow is manual-only. There is no recurring schedule and no automatic five-hour loop in this prototype.

## Rotation design (not enabled yet)

A safe rotation controller must start and verify a replacement before draining the old worker. It must never remove a control-plane member until etcd quorum and replacement membership are confirmed. A cron schedule alone is not a reliable guarantee: GitHub scheduled workflows can be delayed, and hosted runner availability is not a continuous-service SLA.

For a production-like experiment, prefer a persistent external coordinator and durable state store. The GitHub Actions workflow can then act as a finite worker pool rather than pretending the ephemeral runner VMs are permanent servers.
