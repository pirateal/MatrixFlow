# Claude Code two-runner experiment

This experiment gives Claude Code a real Ubuntu controller runner and a separate Ubuntu worker runner.

- Runner 1 runs Claude Code with the locally hosted Ling 3.0 Tiny 8B model through Ollama's Anthropic-compatible endpoint.
- Runner 2 runs an independent CPU-only worker agent.
- Runner 1 publishes a short-lived authenticated rendezvous endpoint through a Cloudflare Quick Tunnel.
- Runner 2 downloads the one-run endpoint/token artifact and polls the controller for jobs.
- Claude Code receives a small CLI to submit work and retrieve results. It must design its own workload partitioning, scheduling, verification and performance measurement.
- Both runners are ephemeral GitHub-hosted Ubuntu runners. The tunnel and bearer token are temporary and are not stored in the repository.
- The worker executes commands only inside its isolated GitHub Actions job sandbox. No GPU/CUDA is used.

The test passes only if Claude Code creates a working distributed demo, executes tasks on both distinct hosts, records hardware identities and timing, and verifies exact equality against a reference result. Merely contacting the worker does not count.

Artifacts contain controller logs, worker logs, generated source and results. Do not merge this experiment into main without explicit approval.
