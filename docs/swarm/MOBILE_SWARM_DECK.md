# MatrixFlow Mobile Swarm Deck

**Branch:** \`matrixflow-mobile-swarm-console-v1\`  
**Web UI:** \`docs/swarm/index.html\`  
**Read-only status server:** \`experiments/hardware_pool/swarm_console.py\`  
**Worker fabric:** existing \`experiments/hardware_pool/pool_fabric.py\` and authenticated MatrixFlow reverse-link/MuxTunnel.

## What the preview launches

The workflow \`.github/workflows/matrixflow-mobile-swarm-console.yml\` starts:
- One Ubuntu 24.04 controller runner.
- Four Ubuntu 24.04 x86-64 worker runners.
- Four Ubuntu 24.04 ARM64 worker runners.
- Four active slots and four warm-standby slots.
- A mobile-first web console and a separate authenticated worker relay.
- Four bounded FP4 vector-add tasks submitted to the real SQLite lease manager.

The worker relay reuses the existing GitHub Actions run/job identity validation, pinned inner TLS, and MuxTunnel. It does not add worker inbound ports, Tailscale, SSH, a public Ollama endpoint, arbitrary shell execution, or arbitrary TCP forwarding.

## Dashboard pages

- **Overview:** live active/standby counts, CPU/RAM totals, task counts and Sydney clock.
- **Servers:** actual worker CPU model, architecture, logical CPUs, cache levels, memory, root storage and accelerator-tool detection.
- **AI Lab:** browser-side OpenAI-compatible chat client. The operator supplies an endpoint and optional key; the key stays in session storage for the current browser tab and is sent directly to the configured provider. The MatrixFlow backend does not receive or store it.
- **Tools:** local FP4 vector-add and 2-input truth-table demonstrations.
- **Arcade:** FP4 sequence memory game and 8×8 binary lattice.
- **Network:** transport boundaries and controller event history.

The current worker runtime advertises only \`system.inspect\` and \`fp4.vector_add\`. It does not currently install/register Ollama, llama.cpp, Whisper, TTS, or arbitrary hosted web apps. The AI Lab therefore supports a model endpoint the operator already controls; it does not pretend a model is running on a worker. Similarly, service capabilities are shown separately from hosted web pages or OS processes, which this worker inventory does not enumerate.

## Public web boundary

The Cloudflare Quick Tunnel exposes only the dashboard HTTP server. Its API is read-only:
- \`GET /\` — static dashboard.
- \`GET /api/v1/health\` — health response.
- \`GET /api/v1/status\` — deliberately sanitized inventory, pool roles, task counts and recent events.
- All POST requests are rejected.

The status API omits hostnames, CPU feature flags, interface details, private addresses, credentials, worker RPC, and lease tokens. It does expose the resource inventory requested for this demonstration, so treat the temporary URL as publicly shareable. The worker relay uses a different Quick Tunnel and remains protected by the existing MatrixFlow admission and TLS checks.

## Launch and lifetime

Pushes to this branch run the preflight and launch the eight-runner preview. The current workflow is intentionally time-bounded to about 30 minutes; GitHub-hosted runners are ephemeral. The Quick Tunnel URL is posted to issue #526. When the workflow ends, the public preview and runner sessions stop. This is a demonstration deployment, not a permanent production control plane or durable server fleet.

## Verification

Preflight compiles the pool/network/dashboard Python code, runs the existing hardware-pool test suite, checks the dashboard JavaScript with Node, and tests that the status API is read-only and does not expose raw CPU flags or network interfaces.

No merge to \`main\` is performed by this branch.
