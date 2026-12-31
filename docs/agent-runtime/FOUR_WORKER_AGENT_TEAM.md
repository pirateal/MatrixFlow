# MatrixFlow Four-Worker Agent Team

**Branch:** `matrixflow-four-worker-agent-team-v1`  
**Workflow:** `.github/workflows/matrixflow-four-worker-agent-team.yml`  
**Runtime:** CPU-only Ollama + OpenCode on Ubuntu 24.04 GitHub-hosted runners  
**Reference model:** `maternion/ling-3.0-tiny:8b`

## Objective

Qualify a small AI engineering team rather than merely launching several model processes. One model-powered controller inspects the repository, decomposes a mission into four independent assignments, and publishes a dispatch package. Four separate GitHub Actions matrix jobs each run their own local model and OpenCode instance, execute one specialist assignment, and return code, tests, documentation and an execution report. A final controller stage collects the outputs and independently reruns the tests/builds.

The four initial specialist profiles are:

1. Linux and systems engineering.
2. 3D and visualization engineering.
3. AI and software engineering.
4. MatrixFlow hardware and FP4 engineering.

The controller is expected to delegate based on the mission and repository evidence. These are starting specialties, not fixed limits on what an agent may learn or execute.

## Run topology

```text
Controller plan runner (LLM + OpenCode)
       |
       | matrixflow-agent-team-dispatch artifact
       v
+--------------+ +--------------+ +--------------+ +--------------+
| Worker 01    | | Worker 02    | | Worker 03    | | Worker 04    |
| Linux        | | 3D           | | AI/software  | | FP4/hardware  |
| Ollama       | | Ollama       | | Ollama       | | Ollama        |
| OpenCode     | | OpenCode     | | OpenCode     | | OpenCode      |
+--------------+ +--------------+ +--------------+ +--------------+
       |                |                |                |
       +----------------+----------------+----------------+
                                |
                                v
                Controller integration runner
                artifact collection + independent tests
```

Each matrix worker is a separate Ubuntu 24.04 hosted runner job with its own CPU, memory, filesystem, Ollama service, downloaded model and OpenCode process. No shared RAM or shared filesystem is assumed.

## Communication in this first qualification

This stage uses GitHub Actions artifacts as the controller-to-worker dispatch mailbox and worker-to-controller result mailbox. It deliberately does not create a new public network endpoint or use Cloudflare. GitHub artifact transfer is asynchronous: workers receive the same run-scoped dispatch package after the controller finishes planning, then return separate artifacts for the integration stage.

This proves task delegation and result collection, but it is not yet a live peer-to-peer network, durable task queue, or always-on controller. The next networking stage should connect this workflow to MatrixFlow's existing authenticated reverse-link/MuxTunnel and hardware-pool fabric, rather than building a parallel network or introducing Tailscale.

## Worker execution and evidence

The reusable bootstrap script `.github/scripts/setup-matrixflow-agent-runtime.sh`:

- installs Ollama on the ephemeral runner and starts a runner-owned CPU service;
- selects the portable CPU backend and disables the known problematic AMX backend on affected hosted Intel VMs;
- pulls `maternion/ling-3.0-tiny:8b` and creates the local alias `matrixflow-agent`;
- makes a real inference request and verifies its response;
- installs OpenCode locally without a global root install;
- configures the OpenAI-compatible local Ollama endpoint and a bounded MatrixFlow agent.

The controller must produce a plan and four task files. Each worker must use OpenCode's actual read, write and shell tools, create its assigned files under its own `deliverables/worker-NN/` directory, and write `REPORT.md` with exact commands and real results.

The final integration stage checks the expected deliverables, compiles Python sources, reruns Python unit tests, runs `npm ci` and a Vite production build for the 3D project, and writes `AGENT_TEAM_SUMMARY.md` plus JSON evidence. A report file or successful model response alone does not count as a completed engineering task.

## Boundaries

- The branch is isolated; `main` is not modified.
- No agent pushes commits or changes existing MatrixFlow source.
- No Copilot.
- No Tailscale.
- No Cloudflare tunnel or externally exposed endpoint in this stage.
- No production credentials are passed to model processes.
- Worker artifacts are retained for 30 days for inspection.
- A workflow failure is recorded as a failed qualification, not hidden by an artifact-upload success.

## Qualification gates

A full pass requires all of the following:

1. The controller model uses OpenCode to inspect the repository and create four valid task files.
2. Four distinct worker jobs start and record distinct runner hostnames and hardware inventories.
3. Each worker independently verifies local Ollama inference.
4. Each worker runs OpenCode and completes actual read, write and shell tool calls.
5. Each worker creates its assigned deliverables and a truthful report.
6. The controller collects all four artifacts.
7. The integration runner independently reruns all Python tests and the 3D production build.

A pass establishes a working four-worker engineering prototype. It does not establish unattended production development, automatic controller failover, durable cross-run task recovery, or live MatrixFlow peer networking.
