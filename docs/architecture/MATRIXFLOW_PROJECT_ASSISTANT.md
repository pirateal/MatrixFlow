# MatrixFlow Project Assistant — CPU Runner and Cloudflare Dashboard

**Branch:** `matrixflow-project-assistant-v1`  
**Base:** `matrixflow-public-tools-network-v1`  
**Purpose:** an observable assistant you can interview with project tasks, challenge, and evaluate before granting execution privileges.

## What this first milestone does

- Starts a GitHub-hosted Ubuntu 24.04 runner.
- Installs Ollama and runs a configurable local model on CPU (default: `deepseek-coder:1.3b`).
- Starts an anonymous, rate-limited MatrixFlow assistant API and serves `docs/assistant/index.html`.
- Exposes the dashboard through a temporary Cloudflare Quick Tunnel with no login or access token.
- Shows runner architecture, logical CPU count, load average, RAM, disk, model health, task queue and runner uptime.
- Accepts tasks, asks the local model to decompose them, displays subtasks, questions, assumptions, risks and acceptance criteria, and lets you accept or cancel the breakdown.
- Supports follow-up text chat for the interview.
- Public read tools are disabled by default per task. A task must explicitly opt in before any query is sent to a third-party public API.
- Records a timestamped audit trail of model requests, model metrics, proposed public-tool calls, tool arguments, tool output, task state transitions and errors.
- Offers browser microphone speech-to-text and device speech synthesis text-to-speech.

## Important execution boundary

This is an **open public interview and planning milestone**, not an autonomous code execution agent yet. Anyone who obtains the temporary URL can read the session tasks and submit prompts. It does not expose shell execution, arbitrary Python, project file writes, GitHub writes, SSH, or worker RPC. Accepting a plan records your review; it does not run the plan. Only the fixed, allowlisted public read tools in the tool catalogue can be called during planning.

The model runs locally in Ollama on the GitHub runner. Model output is treated as untrusted data, then validated against the plan schema and public-tool registry. Every read-tool call is recorded before and after execution. No provider key is sent to the browser. Public-service requests are only executed for tasks where you tick the explicit consent checkbox; otherwise proposed lookups are shown as skipped in the trace.

## Open public test access

No Cloudflare account, dashboard login, GitHub secret, API token or user registration is required. Anyone who knows the temporary Quick Tunnel URL can load the page, see the tasks and submit prompts while the session is online.

**Treat this as a public demonstration room, not a private workspace. Do not enter passwords, API keys, personal information, private source code, confidential design information or anything you would not publish.** The URL is not an access-control mechanism.

The public API applies per-IP limits: 180 read requests per minute, 30 write requests per minute, four task creations per IP every ten minutes, twenty chat messages per minute, and a global limit of three queued/planning tasks. These are abuse and resource safeguards, not authentication. A shared/NATed IP can cause users to share a limit.

The agent is planning-only in this milestone. It cannot execute shell commands, run arbitrary Python, alter files, push commits, or administer GitHub. Public lookup tools still require task-level opt-in. Do not enable them for prompts containing non-public information.

## Session lifetime and Cloudflare

This prototype uses a Cloudflare **Quick Tunnel**. It needs no Cloudflare account or domain and supplies a temporary `trycloudflare.com` address. The address and backend stop working when the GitHub runner ends; the default session is 30 minutes. This is for evaluation, not a permanent production hostname.

For private or durable use later, add Cloudflare Access or another proper identity layer and use durable task storage. A no-login public mode must not be reused for private project work.

## Voice interface

- **Text-to-speech:** uses the browser/device `SpeechSynthesis` implementation.
- **Speech-to-text:** uses `SpeechRecognition` or `webkitSpeechRecognition` when the browser supports it. Availability differs between browsers. Some browsers use a remote recognition service and send audio outside the device; this interface shows a notice before use. It does not upload raw audio to the MatrixFlow runner.
- If speech recognition is unavailable, type into the same chat field. The assistant always accepts text.
- Microphone permission is requested only after you press the Speak button. Reply speech is off until you enable it.

## Model selection

The workflow defaults to `deepseek-coder:1.3b` to keep the CPU memory/download footprint modest. Use **Run workflow** inputs to select another Ollama model tag, such as a locally validated model that fits within the GitHub runner's RAM. The workflow sets CUDA, ROCm and HIP visibility to disabled values; this is a CPU-only qualification path.

## Local development

Install Python 3.12. From the repository root:

```bash
PYTHONPATH=experiments/agent_assistant:experiments/agent_network python experiments/agent_assistant/server.py --host 127.0.0.1 --port 8080
```

Set `MATRIXFLOW_ASSISTANT_PUBLIC_MODE=1` and `OLLAMA_HOST` in the environment first. Start Ollama locally and pull a model. Then open `http://127.0.0.1:8080`.

Run tests:

```bash
PYTHONPATH=experiments/agent_assistant:experiments/agent_network python -m unittest discover -s experiments/agent_assistant -p "test_*.py" -v
```

## Audit and persistence

Tasks, plans, messages and events are stored in a SQLite database using WAL mode on the runner's temporary disk. The database survives process restarts within that runner session but is lost when the hosted runner is destroyed. The workflow deliberately does not upload raw transcripts or the database as public artifacts.

A later milestone should connect the task ledger to MatrixFlow's existing durable storage model so tasks can survive runner cycling. Keep the current separation between task records, worker execution, model providers and public skill adapters.
