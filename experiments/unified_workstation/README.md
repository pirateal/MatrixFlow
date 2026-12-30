# MatrixFlow Unified Workstation

One local-first workstation that joins the previously separate Operations Console,
Linux desktop, browser IDE, Ollama inference endpoint and MatrixFlow expert agents.

## What is included

- **Ubuntu XFCE desktop** in a Webtop container, with persistent configuration.
- **Browser IDE** using Code-server. It opens the same persistent workspace tree used by the agents.
- **Six specialist roles:** coordinator, architect, planner, coder, reviewer and operations.
- **Ollama model inventory and pull controls** for Qwen 3 4B, Qwen 2.5 Coder 3B, Qwen 3 8B and Qwen 2.5 1.5B.
- **Tool calling** for repository text inspection, system status, bounded MatrixFlow reference benchmarks and isolated workspace file operations.
- **Persistent workspaces** under state/workspaces/<role>/.
- **Start, restart and shutdown buttons** backed by a strict Docker Compose service allowlist.
- **Eight-runner CI capacity test** to exercise eight independent GitHub-hosted CPU workers in parallel and aggregate their reports.

The expert roles are separate system prompts routed to a tool-calling model. This is a
Mixture-of-Experts-style agent council, not a claim that the base LLM itself is a
sparse MoE architecture.

## Start on Windows

Requirements: Docker Desktop with Linux containers, Python 3.10+, and an Ollama host
service for GPU-backed inference (recommended). Your existing Windows Ollama can
use the RTX 3060. The optional bundled Ollama container is CPU-only.

1. Open experiments/unified_workstation in the repository.
2. Double-click start-local.bat.
3. No username or password is required. The desktop and editor are reachable only from this PC because their ports bind to 127.0.0.1.
4. The dashboard opens at http://127.0.0.1:8765. The desktop is at http://127.0.0.1:3001 and Code-server is at http://127.0.0.1:8443.
6. In Models & inference, pull qwen3:4b and optionally qwen2.5-coder:3b. You can also use a previously installed model if it appears in the local Ollama inventory.

On first start the script checks the existing host Ollama API at port 11434. If it is
not reachable, it starts the optional CPU-only Ollama container on port 11435 and points
the workstation at it. The bundled model can be pulled from the Models panel.

## Linux launch

From this directory:

    python3 setup_local.py --ensure-env
    docker compose up -d webtop code-server
    python3 server.py

If a local Ollama service is available at http://127.0.0.1:11434, the agent panel
will discover its installed models. To use the bundled CPU-only service instead:

    docker compose --profile bundled-llm up -d ollama
    MATRIXFLOW_OLLAMA_BASE_URL=http://127.0.0.1:11435 MATRIXFLOW_BUNDLED_OLLAMA=1 python3 server.py

## Agent operation model

Each agent has a separate workspace. Model tool calls can:

- list role workspaces;
- read an approved text file from another agent's workspace;
- write source/text proposals only inside the active role's own workspace;
- read approved text files from the MatrixFlow repository;
- inspect safe host and container status;
- run a bounded 16/32/48/64-square integer matrix reference workload;
- test Python drafts inside an offline, read-only Docker sandbox with CPU, memory and process limits.

They cannot execute host shell commands, run arbitrary Python on the host, modify the
repository, access secrets, push to GitHub or merge code. The optional Python test tool
runs only the active agent's own file in a temporary Docker container with no network,
a read-only workspace mount, 1 CPU, 256 MiB memory and a 32-process limit. The coder writes proposals in
state/workspaces/coder/; the reviewer can inspect those files and writes its own
review in state/workspaces/reviewer/. Use Code-server to inspect the artifacts and
manually promote reviewed changes into the repository.

The four-agent Council action invokes planner, architect, coder and reviewer
sequentially. It prefers Qwen3 4B for planning/review, Qwen3 8B for architecture and
Qwen2.5 Coder 3B for implementation when installed; otherwise it falls back to the
model selected in the dashboard. Running sequentially avoids loading several large
models in RAM/VRAM at once. The coordinator and operations roles can be run separately.

## Desktop controls

The dashboard provides:

- **Start:** docker compose up -d webtop code-server (and bundled Ollama if selected).
- **Restart:** restarts the allowlisted desktop/editor/model services.
- **Shutdown:** stops those services without killing the small loopback control process,
  so the page stays available and its Start button can bring the environment back.

The control plane invokes fixed argument arrays; it does not accept shell strings.
The UI and control API bind to 127.0.0.1:8765 and reject non-loopback clients and
cross-origin mutations. Desktop and IDE ports also bind to loopback.

**Do not expose ports 8765, 3001, 8443 or 11434/11435 directly to the public internet.**
The local desktop and code editor have no app-level login because they bind only to
127.0.0.1. The hosted preview uses one random 192-bit session grant at the reverse
proxy. Open the dashboard's one-click links for the desktop and editor; each link sets
a Secure, HttpOnly browser cookie and redirects to the clean URL. No username or
password prompt is shown. The token is never printed in public Actions logs or summaries.
It is encrypted into a one-day handoff artifact, and the temporary runner stops on
cancellation or at the end of the session. Treat the links as private; anyone holding
one can access that temporary workstation while it remains online.

## Eight-runner experiment

The workflow matrixflow-unified-workstation.yml starts eight independent
ubuntu-24.04 GitHub-hosted jobs. Each executes the same deterministic CPU reference
probe and returns host/architecture/resource metadata plus a checksum. An aggregate job
requires all eight distinct reports and matching results.

These are **ephemeral CI machines**, not eight permanent worker servers. They test
parallel acquisition and result aggregation; they do not host the desktop or remain
available after the workflow exits. If GitHub concurrency limits are reached, some
jobs may queue.

## Current scope and next engineering gates

- The Linux desktop and browser IDE are Docker services on the selected local host.
- Host Ollama can use the host GPU; the bundled Ollama fallback is CPU-only.
- Agent workspaces persist on the host while the state/ directory is retained.
- CI validates the API, Compose configuration, safe tools and eight-worker report path.
- No live MatrixFlow overlay telemetry adapter or full remote runner scheduler is claimed
  by this workstation release yet.
- No code is automatically copied from agent workspaces into the repository; human
  review remains required.

For a fresh installation, the system does not invent live worker counts. It shows only
the local host and Docker service state that it can actually inspect.


## Six-agent swarm and complete handover

The **Swarm & handover** page runs all six specialist roles in one round:
coordinator, architect, planner, coder, reviewer and operations. The first assigned role
rotates on successive runs using a persistent round-robin cursor. Each specialist
receives the original request and, after the first turn, the complete preceding agent
output. Each handover record stores the full UTF-8 payload, sender, recipient, sequence,
byte count and SHA-256 receipt. The page displays per-agent task counts, tool calls,
cumulative execution time, queue depth, current owner, turn latency and overall turns
per active minute.

Inference is intentionally sequential: one selected model services the six roles in turn
to avoid loading multiple large models into RAM/VRAM. This is a role-specialist agent
orchestration swarm, not six simultaneous model processes. Each agent uses the existing
bounded tool allowlist and writes only in its own isolated workspace. No GitHub push or
merge is automatic.

The **MatrixFlow fabric** page links to FP4 logic, cache compute, reversible lattice,
authenticated network, checkpoint handover, agent-network and asynchronous circuit
records. It separates repository qualification evidence from components currently
running in a workstation session.

The hosted demo workflow starts an Ubuntu desktop, Code-server, CPU Ollama and the
workstation API behind HTTPS endpoints protected by one shared passwordless session
grant. Dashboard, desktop and editor are click-once links with no typed login. The
grant is encrypted into a one-day artifact and omitted from public logs and summaries.
The runner is temporary; it is not a persistent MatrixFlow worker pool.
