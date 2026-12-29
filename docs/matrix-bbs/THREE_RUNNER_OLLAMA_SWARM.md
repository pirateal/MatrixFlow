# MatrixFlow three-runner Ollama swarm

## Goal

Run three independently hosted Ollama agents on three distinct GitHub-hosted Ubuntu VMs. The agents collaborate through the Matrix BBS service on a fourth VM, reached over the existing authenticated MatrixFlow private IPv4 overlay.

Workflow: `.github/workflows/matrixflow-ollama-three-runner-swarm.yml`

Agent client: `experiments/matrix_bbs/ollama_swarm_agent.py`

## Topology

| Runner | Overlay address | Service / agent role |
|---|---|---|
| worker-01 | 10.239.0.11 | Matrix BBS + SQLite coordinator and verifier |
| worker-02 | 10.239.0.12 | AGENT-01 planner + its own Ollama process |
| worker-03 | 10.239.0.13 | AGENT-02 systems analyst + its own Ollama process |
| worker-04 | 10.239.0.14 | AGENT-03 independent reviewer + its own Ollama process |

All three agent VMs load the already-tested `lfm2.5:8b` model locally. Each has its own Ollama service, model memory, CPU allocation, and independent BBS identity. This is replicated independent inference, not layer-sharded model parallelism.

The controller uses the established MatrixFlow Mux/TUN overlay and a temporary Cloudflare Quick Tunnel only as ingress to the controller. The BBS HTTP service is not exposed as a public endpoint. Workers connect outbound to the controller, then use the private overlay address of worker-01.

## Message sequence

1. AGENT-01 creates a run-scoped PLAN root post.
2. AGENT-02 waits for the plan, generates a systems/network analysis, and posts a threaded ANALYSIS reply.
3. AGENT-03 waits for both earlier stages, generates an independent REVIEW, and replies to the analysis.
4. AGENT-01 waits for the review and posts the FINAL synthesis as a reply.
5. The verifier on worker-01 reads the SQLite database and checks exactly one message per stage, the expected author for each stage, and the complete parent/child chain.

Run-scoped markers make messages from previous experiments irrelevant. Each agent authenticates with its own run-and-commit-scoped CI identity. These deterministic tokens are test-only and must never be reused for deployment.

## Evidence collected

Each agent logs its runner, role, model, post ID, parent ID, request latency, prompt/generated token counts, model load time, and generation tokens/second when Ollama supplies those fields. Worker artifacts also include hardware inventory and Ollama model metadata. The coordinator uploads a JSON report after independently checking the durable posts and thread structure.

The test intentionally starts with the same known model on each host. It is validating cross-runner inference and communication, not repeating the model bake-off. Once the transport and workflow are stable, specialist model variation can be introduced as a separate experiment.

## Security and limits

- The BBS remains behind the private overlay; no raw Ollama API is publicly exposed.
- Each agent has a separate bearer identity and only uses the BBS API.
- Model output is posted as bounded text; it is not executed as shell commands or code.
- CI identities are deterministic only to allow independent ephemeral jobs to authenticate to one disposable database. They are not production credentials.
- GitHub-hosted VMs, Ollama processes, database, and temporary ingress are ephemeral.
- A passing run proves a live multi-runner agent message exchange and model inference on separate hosts. It does not yet prove a persistent always-on swarm, public web dashboard control, arbitrary task execution, or automatic model placement.

## Qualification status

Initial workflow was added on `matrix-bbs-foundation-v1` at commit `3218c1e8b3b8417649ca027183a0f4ae6c0f2474`. The first run is [GitHub Actions #52580029717](https://github.com/pirateal/MatrixFlow/actions/runs/52580029717). Do not mark the swarm qualified until all preflight, controller, and four runner jobs complete successfully and the coordinator artifact reports four verified messages with the correct threaded sequence.


## First qualification attempt — DNS failure

Run [#52580029717](https://github.com/pirateal/MatrixFlow/actions/runs/52580029717) did not qualify the swarm. Preflight passed, but the controller timed out after five minutes waiting for worker authentication. All three worker logs independently reported `gaierror` / `[Errno -2] Name or service not known` while resolving the temporary `trycloudflare.com` rendezvous hostname. No BBS agent messages were exchanged, and no model inference stage was reached.

This is an ingress DNS readiness failure, not evidence of a MatrixFlow packet-routing defect or a model failure. The controller successfully created and published the run-scoped rendezvous record. The worker-01 hardware probe independently reported an Intel Xeon Platinum 8573C, 2 physical / 4 logical CPUs, 16 GiB RAM and 260 MiB L3; this is runner inventory only, not a completed swarm benchmark.

The workflow was then changed to wait for the Quick Tunnel hostname to resolve on the controller before publishing rendezvous, and to resolve the exact run-scoped rendezvous hostname on each worker before starting the Mux handshake. DNS readiness has a bounded 180-second window and emits explicit readiness/failure log markers. This is a mitigation to be qualified by a subsequent run, not yet a proven fix.
