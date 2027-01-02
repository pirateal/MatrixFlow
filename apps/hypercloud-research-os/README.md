# HyperCloud Research OS

FastAPI control plane and CPU-only Ollama research worker for the MatrixFlow research lab.

## Control plane capabilities
- SQLite task queue on the Railway persistent volume.
- Worker registration, heartbeat, task leases and lease renewal.
- Expired task lease recovery and owner-validated completion.
- Dashboard for queue state, workers and event history.
- Optional worker API authentication with `WORKER_TOKEN`.

## CPU-only Ollama worker

The worker runs outside Railway on a machine with Ollama installed. It requests CPU inference explicitly with `num_gpu: 0`, polls for tasks, renews its lease during model execution, and posts the model's actual response. It does not execute generated shell commands, edit repositories, or claim tests were run.

Install and start Ollama separately, then pull a small CPU-capable model such as `qwen2.5-coder:3b`. In a terminal:

```bash
python -m pip install -r requirements.txt
```

Set the worker environment:

```bash
export HYPERCLOUD_URL=https://research-os-production.up.railway.app
export OLLAMA_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen2.5-coder:3b
# Set this only if WORKER_TOKEN is configured on the server:
# export WORKER_TOKEN='your-shared-secret'
python worker.py
```

On Windows, set the same variables with `set` in Command Prompt before running `python worker.py`.

Optional settings: `WORKER_ID`, `WORKER_NAME`, `POLL_SECONDS`, `HEARTBEAT_SECONDS`, and `OLLAMA_TIMEOUT`.

## API and local run
- Dashboard: `/`
- Worker API docs: `/docs`
- Health: `/api/health`
- State: `/api/state`

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

## Security and limitations
The public test dashboard has no login. Anyone who discovers the URL can view it and submit tasks. Do not enter secrets or confidential material. Configure `WORKER_TOKEN` on the service and the same value on each worker before using it beyond a controlled test. The worker token protects worker registration, heartbeat, claim and completion endpoints when configured. Task submission remains public for this test deployment.

This milestone provides real model inference and durable task reporting, not a general autonomous coding agent. Model answers are not independently verified code changes. Repository editing, command execution, GitHub runner adapters, controller failover and multi-worker orchestration remain separate milestones.
