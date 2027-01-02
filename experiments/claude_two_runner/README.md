# Claude Code autonomous two-runner / multi-agent lab

This experiment gives a lead Claude Code agent on one ephemeral Ubuntu runner authenticated access to a second, independent Ubuntu runner. The goal is to test environmental discovery, remote machine operation, resource utilization, and autonomous multi-agent orchestration.

## Runner roles

- **Runner 1 — lead operator:** Ollama hosts the configured Ling 3.0 Tiny 8B model under the Claude Code-compatible model alias. Claude Code is asked to inspect the environment, decide how to divide work, operate Runner 2, and coordinate the experiment.
- **Runner 2 — remote machine:** starts a small authenticated worker bridge client. Claude Code may install and launch a second AI assistant/runtime on this machine, subject to its actual CPU, RAM, disk, and time limits. It may also use the runner for ordinary builds, tests, and compute tasks.
- **Connection:** Runner 1 publishes a temporary authenticated rendezvous endpoint through a Cloudflare Quick Tunnel. Runner 2 retrieves the short-lived endpoint/token artifact and registers with the controller. Cross-host commands and results travel through the authenticated bridge.

## What Claude Code is expected to do

1. Discover both hosts and their hardware, operating systems, available tools, and network configuration.
2. Validate authenticated remote operations, data exchange, and recovery where practical.
3. Independently choose whether and how to install a second CPU-only AI assistant on Runner 2; run an actual inference test if installation succeeds.
4. Delegate a bounded independent engineering task to that assistant, retrieve its output, review it, and run tests.
5. Decide how to allocate work between the lead agent, second assistant, and ordinary CPU resources.
6. Measure task completion, resource use, setup overhead, network transfer/latency, and speedup or slowdown against a baseline where feasible.
7. Produce a reproducible `multi_agent_lab/` project with source, tests, README, logs/transcripts, and machine-readable `results.json`.

The task intentionally does not prescribe a fixed distributed architecture, model, worker role, or benchmark. Claude Code should choose an approach based on observed conditions and adapt when it encounters problems.

## Safety and limits

- Both machines are ephemeral GitHub-hosted Ubuntu runners. No persistent host access is granted.
- Remote execution is limited to Runner 2's isolated worker workspace.
- The experiment must not inspect or disclose secrets, credentials, personal data, or unrelated environment variables.
- No changes to GitHub settings, secrets, workflows, branches, or persistent infrastructure are authorized from within the agent session.
- CPU only: disable CUDA/GPU execution and verify CPU use. No Tailscale.
- Do not expose unauthenticated model servers publicly. Keep local services bound to localhost and use the authenticated bridge for cross-host coordination.
- Model downloads and runtime installation may fail due to runner limits, network access, or compatibility. Report failures honestly; do not fabricate an agent launch or distributed speedup.

## Running and evidence

The workflow is `.github/workflows/matrixflow-claude-code-two-runner.yml` and runs on pushes to the isolated lab branch or manual dispatch. Evidence artifacts include controller and worker diagnostics, generated project files, and logs. The experiment is considered a full multi-agent pass only if the second assistant is actually launched and invoked, its delegated output is independently checked, and the results are documented. A successful two-host command alone is only a connectivity milestone.

Do not merge this experiment into `main` without explicit approval.
