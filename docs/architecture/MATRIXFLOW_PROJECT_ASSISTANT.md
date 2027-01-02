# MatrixFlow Project Assistant — CPU Runner and Cloudflare Dashboard

**Branch:** `matrixflow-project-assistant-v1`  
**Base:** `matrixflow-public-tools-network-v1`  
**Purpose:** an observable assistant you can interview with project tasks, challenge, and evaluate before granting execution privileges.

## What this first milestone does

- Starts a GitHub-hosted Ubuntu 24.04 runner.
- Installs Ollama and runs a configurable local model on CPU (default: `qwen2.5-coder:3b`).
- Starts an authenticated MatrixFlow assistant API and serves `docs/assistant/index.html`.
- Exposes the dashboard through a temporary Cloudflare Quick Tunnel.
- Shows runner architecture, logical CPU count, load average, RAM, disk, model health, task queue and runner uptime.
- Accepts tasks, asks the local model to decompose them, displays subtasks, questions, assumptions, risks and acceptance criteria, and lets you accept or cancel the breakdown.
- Supports follow-up text chat for the interview.
- Public read tools are disabled by default per task. A task must explicitly opt in before any query is sent to a third-party public API.
- Records a timestamped audit trail of model requests, model metrics, proposed public-tool calls, tool arguments, tool output, task state transitions and errors.
- Offers browser microphone speech-to-text and device speech synthesis text-to-speech.

## Important execution boundary

This is an **interview and planning milestone**, not an autonomous code execution agent yet. It does not expose shell execution, arbitrary Python, project file writes, GitHub writes, SSH, or worker RPC. Accepting a plan records your review; it does not run the plan. Only the fixed, allowlisted public read tools in the tool catalogue can be called during planning.

The model runs locally in Ollama on the GitHub runner. Model output is treated as untrusted data, then validated against the plan schema and public-tool registry. Every read-tool call is recorded before and after execution. No provider key is sent to the browser. Public-service requests are only executed for tasks where you tick the explicit consent checkbox; otherwise proposed lookups are shown as skipped in the trace.

## Before launching the live dashboard

The repository is public, so the temporary dashboard URL must not be treated as a password. The API requires a separate bearer token.

1. Generate a random access token locally:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

2. In GitHub, open **MatrixFlow → Settings → Secrets and variables → Actions → New repository secret**.
3. Create a secret named `MATRIXFLOW_ASSISTANT_TOKEN` and paste in the generated value.
4. Keep the generated value somewhere private. GitHub will not show it again after saving.
5. Run the workflow **MatrixFlow Project Assistant — CPU Runner + Cloudflare Dashboard** from the Actions tab, or push a change to this branch after the secret is configured.
6. Open the dashboard URL from the workflow run summary and enter the same token. The dashboard stores it in this browser tab's `sessionStorage`, not in the URL.

If the secret is absent or shorter than 32 characters, qualification tests still run but the public dashboard session is not started.

## Session lifetime and Cloudflare

This prototype uses a Cloudflare **Quick Tunnel**. It requires no Cloudflare account or domain, but it gives the service a temporary `trycloudflare.com` address. Anyone who learns the URL can load the page, but the task and status APIs remain token-protected. The address and backend stop working when the GitHub runner ends; the default session is 30 minutes. This is for evaluation, not a permanent production hostname.

For an always-on dashboard, the next deployment stage should use an authenticated, named Cloudflare Tunnel or a Cloudflare Worker/Static Assets app with durable task storage. That requires connecting the relevant Cloudflare account and setting up production identity/access controls.

## Voice interface

- **Text-to-speech:** uses the browser/device `SpeechSynthesis` implementation.
- **Speech-to-text:** uses `SpeechRecognition` or `webkitSpeechRecognition` when the browser supports it. Availability differs between browsers. Some browsers use a remote recognition service and send audio outside the device; this interface shows a notice before use. It does not upload raw audio to the MatrixFlow runner.
- If speech recognition is unavailable, type into the same chat field. The assistant always accepts text.
- Microphone permission is requested only after you press the Speak button. Reply speech is off until you enable it.

## Model selection

The workflow defaults to `qwen2.5-coder:3b` to keep the CPU memory/download footprint modest. Use **Run workflow** inputs to select another Ollama model tag, such as a locally validated model that fits within the GitHub runner's RAM. The workflow sets CUDA, ROCm and HIP visibility to disabled values; this is a CPU-only qualification path.

## Local development

Install Python 3.12. From the repository root:

```bash
PYTHONPATH=experiments/agent_assistant:experiments/agent_network python experiments/agent_assistant/server.py --host 127.0.0.1 --port 8080
```

Set `MATRIXFLOW_ASSISTANT_TOKEN` and `OLLAMA_HOST` in the environment first. Start Ollama locally and pull a model. Then open `http://127.0.0.1:8080`.

Run tests:

```bash
PYTHONPATH=experiments/agent_assistant:experiments/agent_network python -m unittest discover -s experiments/agent_assistant -p "test_*.py" -v
```

## Audit and persistence

Tasks, plans, messages and events are stored in a SQLite database using WAL mode on the runner's temporary disk. The database survives process restarts within that runner session but is lost when the hosted runner is destroyed. The workflow deliberately does not upload raw transcripts or the database as public artifacts.

A later milestone should connect the task ledger to MatrixFlow's existing durable storage model so tasks can survive runner cycling. Keep the current separation between task records, worker execution, model providers and public skill adapters.
