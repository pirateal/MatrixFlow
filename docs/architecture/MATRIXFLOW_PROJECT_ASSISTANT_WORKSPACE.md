# MatrixFlow Project Assistant — Static Workspace Milestone

## What it does

The interview assistant now has an optional project-generation path in addition to task planning, chat, public read-only research tools, voice controls, resource telemetry, and the event ledger.

A user can create a task, describe a website or browser demo in the Project workspace panel, and request a build. The local Ollama model returns a JSON file bundle. The server validates the entire bundle before writing it to a task-specific workspace and exposes an HTTP preview.

## Workspace policy

- Files are confined to a per-task directory below the assistant database directory.
- Allowed extensions: HTML, CSS, JavaScript, JSON, plain text, and SVG.
- Maximum 8 generated files per model request (workspace validator hard cap: 12).
- Maximum 64 KiB per file and 256 KiB per generated bundle.
- Relative paths only; traversal, absolute paths, duplicate names, and unsupported extensions are rejected.
- Only one project-generation model request may run at a time, protecting the CPU runner from concurrent public builds.
- Preview responses use a restrictive Content Security Policy with the browser sandbox enabled, scripts permitted, and outbound network connections blocked.
- Preview iframes use sandbox="allow-scripts" without allow-same-origin.
- No shell, package installation, server-side code execution, arbitrary HTTP, or GitHub write capability is provided.
- Workspace and task history are ephemeral and disappear when the GitHub-hosted runner is stopped.

## API

- POST /api/v1/tasks/{task_id}/build with JSON prompt queues a bounded model-generated static project.
- GET /api/v1/tasks/{task_id} includes files and preview_url.
- GET /preview/{task_id}/index.html serves the generated entry page.
- Nested static assets are served under /preview/{task_id}/{relative_path}.

## Test

Run: PYTHONPATH=experiments/agent_assistant:experiments/agent_network python -m unittest discover -s experiments/agent_assistant -p 'test_*.py' -v

The workflow also compiles workspace.py, runs the assistant test suite, and validates the dashboard JavaScript before opening the public session.

## Public test warning

The no-login Quick Tunnel is intentionally public: anyone with its URL can view and submit tasks while the runner is online. Never enter secrets, private source code, credentials, or personal information. The public endpoint is rate-limited and has no persistent storage. This is an evaluation sandbox, not a production deployment.
