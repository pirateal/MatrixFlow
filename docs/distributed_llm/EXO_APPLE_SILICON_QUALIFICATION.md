# EXO Apple Silicon GitHub Runner Qualification

Status: implementation added; execution pending GitHub Actions.

## Goal

Qualify EXO on GitHub-hosted Apple Silicon macOS runners before attempting multi-runner networking. This is deliberately separate from the earlier Linux EXO CPU-cluster experiment.

## Runner configuration

The workflow uses the standard `macos-26` label initially. GitHub documents this as an Apple Silicon ARM64 runner with 3 CPU cores and 7 GB RAM. The larger `macos-26-xlarge` runner is an M2 with 5 CPU cores and 14 GB RAM, but is a larger-runner SKU and may require an eligible organization plan and configuration.

The workflow_dispatch input permits 2, 4, or 8 independent runners. Push-triggered qualification defaults to two to control initial resource use. It does not silently request paid larger runners.

## What each worker does

1. Verify the host is ARM64 and capture macOS, CPU, RAM and disk details.
2. Clone EXO from its upstream repository and record the exact commit.
3. Build the dashboard and install EXO's native Apple MLX extra (`uv sync --extra mlx`).
4. Start EXO with a run-specific namespace.
5. Verify the local EXO API responds.
6. Attempt a small Qwen3 0.6B 4-bit inference through EXO's OpenAI-compatible API.
7. Upload logs, placement metadata, timing and hardware information as a per-worker artifact.

## Important architectural boundary

A successful eight-job matrix is **not** proof of an eight-node EXO cluster. Each GitHub-hosted runner is an isolated ephemeral VM. EXO's upstream README says devices must share a local network and matching EXO build/namespace, and explicitly states that macOS and Linux nodes do not join one another because their MLX builds differ.

This first gate qualifies eight independent Apple Silicon EXO workers. A subsequent networking gate must establish authenticated peer connectivity and actual multi-node placement. Do not report aggregate memory as shared memory or sum independent inference throughput as distributed-model speedup.

## Planned next gates

- Gate A: one Apple Silicon runner installs EXO, starts API and completes small-model inference.
- Gate B: two independent macOS runners qualify with the same EXO commit and namespace.
- Gate C: test EXO peer discovery across GitHub runner isolation; record whether it fails naturally.
- Gate D: evaluate an authenticated MatrixFlow relay/bridge for peer traffic without weakening worker authentication.
- Gate E: only after measured peer membership and placement, expand to 4 and 8 nodes and benchmark scaling.

## Existing work

The prior `matrixflow-exo-cpu-cluster-test` branch attempted a Linux CPU EXO cluster. Its architecture notes record that the first attempt failed during MatrixFlow worker join because the reverse bridge required the explicit plain-WebSocket test option; no inference result was produced. This Apple Silicon qualification does not overwrite that work.

## Safety and scope

- No secrets are printed or uploaded.
- No changes to `main`.
- No paid larger-runner SKU is selected automatically.
- No claim of distributed inference is made until EXO reports placement on multiple distinct nodes.
