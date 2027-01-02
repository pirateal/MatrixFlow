# MatrixFlow remote agent pool and streaming terminal

Branch: `matrixflow-project-assistant-v1`

## Current design

The project assistant controller owns the task broker. Eight optional CPU-only GitHub Actions workers each run one Ollama model and initiate outbound HTTPS requests to the controller. Workers do not accept inbound connections, do not use Tailscale, and do not connect directly to one another.

The controller uses the existing SQLite database in WAL mode:

- `pool_workers`: worker ID, specialist role, model, heartbeat and current lease.
- `pool_jobs`: queued/running/completed/failed jobs and their current lease.
- `pool_chunks`: ordered response chunks for incremental dashboard rendering.

This avoids adding Redis, RabbitMQ, Kafka or another service for an eight-worker prototype. A job is leased to one worker, lease heartbeats extend it during inference, and an expired lease returns the job to the queue so another worker can claim it. The worker can only append to or complete a job currently leased to its own ID.

## Start sequence

1. Run the **MatrixFlow Project Assistant — Open 30-Minute CPU Session** workflow.
2. Open that run's summary and copy the dashboard URL and temporary worker enrolment token from **Remote worker pool**.
3. Run **MatrixFlow Persistent Remote CPU Workers**. Supply the dashboard URL, enrolment token, and desired session duration.
4. The workflow starts eight separate Ubuntu 24.04 CPU runners. Each installs one Ollama model, registers its role and model with the controller, and polls for assigned work.
5. Open the dashboard and use **Remote agent terminal**. Select an online agent, submit a prompt, and watch its streamed response.

The main assistant workflow can launch all eight workers automatically when `enable_swarm` is on (the default). It uploads only the temporary controller URL and app-scoped bootstrap token for workers to attach; each worker immediately exchanges the bootstrap token for its own session credential. The separate worker workflow is retained for manual attachment. The worker session is limited to the remaining controller lifetime.

## Relay API

Dashboard-facing endpoints use the assistant's existing same-origin public-session policy:

- `GET /api/v1/agents`
- `POST /api/v1/agents/jobs` with `{ "worker_id": "agent-02", "prompt": "..." }`
- `GET /api/v1/agents/jobs/{job_id}?after={chunk_id}`

Worker-only endpoints require `Authorization: Bearer <temporary-worker-token>`:

- `POST /api/v1/worker/register`
- `POST /api/v1/worker/heartbeat`
- `GET /api/v1/worker/claim?worker_id=...`
- `POST /api/v1/worker/chunk`
- `POST /api/v1/worker/complete`

Workers keep the token out of prompts and model context. The server never returns it from the dashboard API. The controller creates a fresh random app-scoped bootstrap token for each session and masks it in runner logs. Workers exchange it once for individual random session credentials; the controller stores only SHA-256 hashes of those per-worker credentials. The bootstrap token is passed between the controller and worker jobs in a short-lived Actions artifact so the eight runners can attach automatically. It is not a GitHub token and grants no repository access. Because this is a public repository and a no-login test session, the artifact is not a private secret store: anyone with repository access can download the temporary bootstrap token while the run is active. Treat the entire session as public test infrastructure, not a private deployment.

## Streaming and failure handling

- Ollama streams locally on each worker.
- The worker batches small token fragments before sending them to the controller to reduce HTTP overhead.
- The browser polls for only chunks newer than its last received chunk ID. The remote terminal retains a separate bounded eight-message conversation history for each selected worker, so follow-up prompts keep their own agent context; the user can clear that context explicitly.
- The browser displays model name, first-token latency and measured generation tokens/second when a job completes.
- The worker persists Ollama's actual token count and generation duration with each completed job; the dashboard does not infer a rate from wall-clock latency.
- A worker sends a lease heartbeat during long inference.
- A lost worker's expired lease can be reclaimed by another worker.
- Worker failures are returned as explicit failed job states; partial output remains visible.
- Worker registration is keyed by stable worker ID, so reconnects update the same registry record.

## Security and current limits

- CPU-only: CUDA, ROCm and HIP device visibility are disabled in the worker workflow.
- Controller accepts worker requests only with the random session token; worker URLs must use HTTPS except localhost development.
- The controller binds to loopback behind the existing Cloudflare Quick Tunnel.
- No worker inbound ports, arbitrary shell commands, file access, GitHub writes, or direct peer-to-peer channels are provided.
- The public dashboard remains unauthenticated during this prototype. Anyone with the dashboard URL can submit agent jobs and consume the attached workers. Do not enter secrets or private project data.
- Anyone with the worker enrolment token can attach a worker. Do not publish it in the public dashboard or a public PR comment.
- GitHub-hosted workers are ephemeral; they stop when the workflow duration ends. This is a live test pool, not yet an always-on service.
- The workers currently execute independent jobs. Multi-agent delegation, cross-agent message passing, and coordinator debate are later milestones.
- SQLite is appropriate for this single-controller prototype. If we later run multiple controller replicas, we must revisit shared durable storage and lease coordination.

## Qualification

Automated tests cover worker registration, token rejection, queue assignment, job ownership, streaming chunk cursors, lease heartbeat, completion/failure, metrics persistence, offline-worker reassignment, and dashboard HTTP integration. A live CPU-only Ollama test has also run a real `qwen2.5:1.5b` inference through the worker daemon and controller relay successfully: [run #53255211017](https://github.com/pirateal/MatrixFlow/actions/runs/53255211017). This live test used one worker and a local test controller; it measured 18.44 tokens/second, 2.36 seconds to first token, and 2.75 seconds total generation time. The eight-runner persistent workflow still needs a live dashboard URL and temporary enrolment token before its full remote cohort can be qualified.
