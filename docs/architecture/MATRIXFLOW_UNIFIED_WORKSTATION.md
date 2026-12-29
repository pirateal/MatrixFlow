# MatrixFlow Unified Workstation Architecture

## System boundary

This branch consolidates the dashboard, Linux desktop, browser IDE, local model
endpoint and specialist agents into one local-first workstation.

    Browser
      |
      | http://127.0.0.1:8765 (loopback only)
      v
    Workstation UI + Python control API
      |                         |
      | fixed Compose actions   | Ollama HTTP API
      v                         v
    Docker Desktop            Host Ollama (GPU preferred)
      |                       or bundled CPU-only Ollama
      +-- Ubuntu XFCE / Webtop
      +-- Code-server
      +-- shared persistent state/workspaces
                                  ^
                                  |
                         six role-specific agents
                         | repository read-only tools
                         | role-limited workspace writes
                         | bounded MatrixFlow reference test
                         | offline Python test container

GitHub Actions is a separate batch-validation plane. The eight-worker workflow
starts eight independent hosted Ubuntu jobs, collects deterministic reports,
and stops those machines when the run ends. Those runners are not the desktop
host and are not retained as permanent MatrixFlow nodes.

## Desktop and developer environment

- Webtop provides an Ubuntu XFCE desktop through the browser.
- Code-server provides a browser-based editor and terminal.
- Both mount the same persistent workspace directory.
- Webtop and Code-server each have a separate locally generated password.
- Docker Compose publishes their ports only on 127.0.0.1.
- Shutdown stops the desktop/editor/model containers; it does not power off the
  Windows or Linux host. The local controller remains available to start them.
- Restart uses Compose up with forced recreation, so it also recovers containers
  that were previously stopped.

## Expert-agent model

The specialist roles are coordinator, architect, planner, coder, reviewer and
operations. The four-agent Council runs planner, architect, coder and reviewer
sequentially to avoid loading multiple large models simultaneously.

When installed, the Council prefers:
- Qwen3 4B for planning and review;
- Qwen3 8B for architecture;
- Qwen2.5 Coder 3B for implementation.

The dashboard-selected installed model is the fallback. This is role-routed
tool-calling orchestration over one or more Ollama model tags. It should be
described as an MoE-style agent council, not as proof that the base model is a
sparse Mixture-of-Experts neural network.

## Tool permissions

Tools are default-deny and do not expose a general shell command.

- Repository reads accept only approved text/source file types and remain read-only.
- Workspace reads may inspect another agent's workspace.
- Workspace writes are restricted to the calling role's own folder.
- The MatrixFlow reference benchmark accepts only four fixed small matrix sizes.
- Python test execution accepts only a Python file in the active role's workspace.
  It runs in a Docker container with network disabled, read-only root/workspace,
  capabilities dropped, no-new-privileges, a one-CPU quota, 256 MiB memory and
  a 32-process limit. It has a bounded host-side timeout.
- No tool can write to the repository, invoke GitHub, access environment secrets,
  or merge code.

A container sandbox reduces risk but is not a formal proof against all container
runtime vulnerabilities. Do not mount the Docker socket, host root or secrets into
the sandbox.

## Shutdown/restart controls

The API accepts only start, restart and shutdown actions. These map to fixed
Docker Compose argument arrays and a fixed list of services. It never concatenates
browser input into a shell command.

The controller:
- binds to 127.0.0.1:8765;
- rejects non-loopback clients and unexpected Host values;
- requires a same-origin loopback Origin for mutations;
- does not enable CORS;
- must not be exposed through a public Quick Tunnel.

The desktop and browser IDE have their own passwords. The loopback API is not
intended to be made remote-accessible by simply changing its bind address.

## Persistence

Persistent data lives in experiments/unified_workstation/state:
- webtop settings;
- code-server settings/extensions;
- per-agent workspaces.

The directory is ignored by Git and remains on the local host until the user
deletes it. It is not synchronized to GitHub or another machine automatically.
Back it up separately if it contains work that matters.

## Worker capacity experiment

The validation workflow uses a matrix of eight ubuntu-24.04 workers. Every worker
runs the same deterministic 32x32 integer reference multiplication and uploads
its platform, CPU count, elapsed time and SHA-256 result checksum. The aggregator
requires all eight unique reports and equal checksums.

This demonstrates parallel CI acquisition and result aggregation. It is not
evidence of eight permanent workers, a continuously-running scheduler, distributed
Ollama inference or MatrixFlow overlay routing.

## Live hosted deployment acceptance

The first live hosted deployment is recorded as user-accepted in
[UNIFIED_WORKSTATION_LIVE_VALIDATION.md](UNIFIED_WORKSTATION_LIVE_VALIDATION.md).

- Live deployment workflow run: [#52574379447](https://github.com/pirateal/MatrixFlow/actions/runs/52574379447).
- Tested revision: `956f18f8db1437a9f622608ada4b1b934b441681`.
- A GitHub-hosted Ubuntu runner started the dashboard, Ubuntu desktop, Code-server
  and Ollama; Qwen3 4B and Qwen2.5 Coder 3B were installed.
- Authenticated reverse proxies and three externally reachable HTTPS tunnel
  endpoints passed the workflow's endpoint checks.
- The user then opened the dashboard and exercised the features, reporting that
  the deployment worked well.

This is a successful live demonstration and user acceptance, not merely a CI
simulation. The runner, session credentials and free public tunnel were temporary;
the URLs and password are intentionally not retained in source control.

The deployment also resolved a Code-server proxy configuration issue: its
container upstream on port 8443 speaks HTTP, so Nginx must use an HTTP upstream
scheme even though the public ingress uses HTTPS.

## Readiness and limitations

The CI pipeline validates Python syntax/tests, browser JavaScript syntax, Docker
Compose configuration, local HTTP startup and a real offline sandbox smoke test.
The eight-runner aggregate is checked separately.

Still not included:
- live worker inventory sourced from the authenticated MatrixFlow overlay;
- persistent remote controller or warm-standby service-host migration;
- persistent public remote desktop/editor ingress or a public administrative API;
- automatic promotion of agent-written proposals into the repository.

These are deliberate boundaries. Public browser ingress remains separate from the
private MatrixFlow worker network. A remote deployment needs an owner-managed
hostname, authenticated access proxy, durable storage and failover tests before
the desktop or control API can be published.
