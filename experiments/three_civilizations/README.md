# MatrixFlow: Three Civilizations — 16-runner demonstrator

This branch contains the first integrated, reproducible demonstration of three
AI-inspired societies sharing one simulated world and a 16-worker GitHub Actions
compute cohort.

## Launch

Open the **MatrixFlow — Three Civilizations (16 runners)** workflow in the
repository's Actions tab, select this branch, and run it. The default world seed
is 20261230; changing the seed creates a different deterministic world.

The workflow runs three stages:

1. Sixteen independent runner jobs capture their own guest-visible CPU, memory,
   architecture and L3-cache inventory, compute their assigned terrain tiles,
   and publish a worker bundle.
2. Sixteen receiver jobs download the complete peer bundle set. Each receiver
   verifies its 15 inbound directed messages, the full 240-edge directed
   application-message set, worker identities and hashes, and reconstructs the
   same world.
3. worker-01 publishes the verified 3D dashboard and machine-readable report
   as the matrixflow-three-civilizations-dashboard Actions artifact.

The phases are sequential so a low GitHub Actions concurrency allowance cannot
deadlock workers waiting for peers that are still queued. Up to 16 jobs are
requested in each cohort; GitHub may queue them subject to account limits.

## What is in the world

- Crystalline Commonwealth: FP4 logic, multidimensional lattice and cache-local
  computation doctrine.
- Silicon Federation: conventional CPU/GPU, neural-model, software and memory
  systems doctrine.
- Morphic Collective: adaptive, embodied, event-driven and swarm-intelligence
  doctrine.
- A deterministic 256 × 256 terrain, climate and resource field (65,536 cells).
- Fifteen structured policy agents: strategist, scientist, engineer, diplomat
  and scout for each faction.
- Bilateral diplomacy, research events and a physically constrained abstract
  border-skirmish model.
- Two hundred and fifty-six 16 × 16 terrain tiles, each computed twice on distinct workers (512 distributed tile calls).
- A 16-worker task-placement and message-verification record.

The 3D dashboard shows terrain/territory, capitals, agents, faction research,
diplomacy, event history and per-run worker inventory. It is a completed-run
snapshot, not a permanently running live world.

## Live authenticated 16-node overlay

The experimental live workflow is `.github/workflows/matrixflow-live-overlay-16.yml`.
It requests one controller job plus sixteen worker jobs. It extends the existing
MatrixFlow controller-routed overlay with a 16-address TUN registry, active-job
identity validation, pinned inner TLS, worker inventory registration, 240
directed peer-to-peer TCP checks, and distributed tile task/replica streams.

Ingress uses the already-qualified Pinggy raw-TCP WebSocket path first, with
Cloudflare Quick Tunnel as a fallback. Both paths retain the same pinned inner
TLS certificate and worker identity checks. Pinggy/Cloudflare ingress is a
reachability edge only; it is not the identity or route-policy authority.

The 16-worker live path is experimental until a completed run proves that all
16 workers authenticated, all 240 peer routes passed, all 256 primary and 256
replica tile calls completed or recovered, and every returned tile SHA-256
matched. A workflow being queued or a tunnel hostname being allocated is not
evidence of a successful overlay.

## Transport boundary — important

The 240 directed application messages are currently exchanged through
GitHub Actions artifacts. GitHub authenticates access to the run's artifacts;
the application checks sender/receiver identity, workflow run identity and
SHA-256 integrity.

This is **store-and-forward communication**, not direct worker-to-worker TCP,
QUIC, WireGuard, shared memory or sustained network throughput. The current
MatrixFlow TLS 1.3 / MuxTunnel / TUN overlay is qualified for four workers on
the networking branch, not yet for sixteen. The next networking milestone is
to generalise its worker registry, routing policy, service proxy and recovery
generation to sixteen concurrently authenticated nodes, then move the world
message path from artifact barriers onto that live fabric. Keep the current
artifact path as a correctness/bootstrap fallback.

## Computation and scheduling boundary

The current world workload uses equal-weight cyclic round-robin placement across
the sixteen live worker IDs, with a distinct-worker replica for every tile.
Each compute worker records its own actual guest-visible hardware inventory.
Cache-aware weighted placement is deliberately deferred until a simultaneous
live-worker inventory can be collected by the long-lived MatrixFlow controller;
inventory from an earlier ephemeral runner phase must not be mistaken for the
hardware of a later runner allocation.

The 3D terrain uses deterministic height, rainfall, wind, solar and resource
fields. The abstract vehicle contest uses a fixed-step Newtonian model with
mass, force, drag, velocity, kinetic energy and a terrain modifier. This is a
research demonstrator, **not** a full scientific-grade CFD, climate, rigid-body
or materials solver.

The 15 agents have distinct pre-prompts, roles, decisions and worker
assignments. The first reproducible run uses a structured-policy baseline so
it can run without secrets or model downloads. These are not yet live LLM
conversations. The next AI milestone is to attach the existing
OpenAI-compatible MatrixFlow model gateway to each faction's agent service,
retain its pre-prompt and conversation history, and record real model/tool-call
receipts.

## Redundancy boundary

Every tile has a primary computation and a second copy on another worker.
The verifier chooses a valid primary when available, otherwise it can select a
valid replica. This demonstrates duplicate-result verification and a basis for
task recovery. It is not a persistent warm-standby server pool: GitHub-hosted
runners are ephemeral, and a later run may land on different physical hosts.
Durable world checkpoints, task leases, controller failover and a separately
managed four-worker standby pool are future milestones.

## Local checks

~~~bash
python experiments/three_civilizations/civworld.py self-test
python -m py_compile experiments/three_civilizations/civworld.py
~~~

The workflow runs these checks before acquiring the 16-worker cohort.

## Integrated evolution build update — 2026-12-30

The live 16-node workflow now includes a multi-year civilisation evolution phase after distributed world-tile computation.

### Launch the 16-node live run

Open [MatrixFlow — Live 16-node authenticated overlay](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-live-overlay-16.yml), select branch **matrixflow-three-civilizations-demo**, then choose **Run workflow**. Inputs:

- seed: deterministic world seed (default 20261230).
- years: simulated years (default 30, supported range 1–100).

The hosted topology requests **17 concurrent jobs**: one controller plus sixteen active workers. GitHub may queue jobs according to the repository/account runner concurrency allowance.

### Integrated computation and societies

- 256 × 256 world field (65,536 cells).
- 256 terrain tiles with primary and distinct-worker replica execution (512 tile task calls).
- Every tile runs the existing native MatrixFlow C FP4 LUT2 bit-sliced 4-bit ALU over all 256 cells (65,536 total FP4 results), and compares the result byte-for-byte with the deterministic reference; the report records native versus fallback tiles and SHA-256 receipts.
- Simultaneous guest-visible worker inventory and cache-weighted smooth round-robin placement.
- 16 authenticated worker sessions over pinned inner TLS 1.3, MatrixFlow MuxTunnel and a controller-routed IPv4 TUN overlay.
- 240 separately verified directed worker-to-worker TCP route checks through the controller.
- Three faction doctrines with their own pre-prompts: FP4/CCA/cache-local computation, conventional software/neural systems, and adaptive embodied/event-driven intelligence.
- Fifteen specialist agents (five per faction) execute bounded annual roles across the replay. Thirty simulated years produce 450 structured specialist decisions.
- Technology discovery, infrastructure growth, resource/supply changes, bilateral diplomacy and abstract fixed-step Newtonian vehicle engagements.
- Interactive 3D terrain dashboard with year-by-year replay, faction metrics, agent actions, diplomacy, events and worker inventory.

### Optional live model decisions

The controller can use an OpenAI-compatible MatrixFlow model endpoint for bounded annual faction-budget decisions. Configure:

- Actions variable MATRIXFLOW_MODEL_BASE_URL, pointing to an OpenAI-compatible /v1 API base URL.
- Actions secret MATRIXFLOW_MODEL_TOKEN, if the endpoint requires bearer authentication.
- Optional Actions variable MATRIXFLOW_MODEL_ALIAS.

Each faction is queried on the first year and then every five years. Its own faction pre-prompt is used. The model may return only four numeric budget weights: research, infrastructure, diplomacy and resilience. The engine validates and normalises these weights; model output is not executable code and cannot invoke arbitrary tools. Every attempt is recorded with faction, year, backend and response digest or fallback reason.

If no endpoint is configured, or a request fails or returns an invalid policy, the run uses the faction's deterministic structured policy and records the fallback. The dashboard/report distinguishes accepted model policies from the structured baseline. The first default run does not require a model secret.

### Redundancy and transport boundaries

- Every terrain tile has a primary and a distinct-worker replica. The controller verifies both results when both arrive and can select the valid replica when the primary result is unavailable.
- This is task-level replicated computation and recovery, not a dedicated four-worker warm-standby pool.
- The topology is one controller plus sixteen active workers. Controller-process failover and durable replay of in-flight state are not yet qualified.
- Workers use a controller-routed logical overlay. The 240 directed checks do not represent a direct physical full mesh.
- The dashboard is packaged as an interactive Actions artifact after the run. A persistent browser-facing live dashboard is a separate ingress milestone.
- GitHub-hosted runners are ephemeral and time-limited. A completed run produces a replayable world; it does not leave a permanent civilisation running after the Actions jobs end.
- Terrain/climate/resource fields and the abstract vehicle engagements are research models, not a scientific-grade CFD, planetary weather, rigid-body or materials solver.
- The live model adapter is optional. When it is not configured, agents are structured-policy agents, not live LLM conversations.

### Relevant implementation

- experiments/three_civilizations/civworld.py — terrain, hardware inventory, tile partitioning, replication and initial faction state.
- experiments/three_civilizations/live_fabric16.py — 16-node authenticated overlay and distributed tile execution.
- experiments/three_civilizations/evolution_engine.py — bounded policy adapter and multi-year society simulation.
- experiments/three_civilizations/evolution_dashboard_template.html — interactive 3D year-by-year observer.
- .github/workflows/matrixflow-live-overlay-16.yml — controller and sixteen worker jobs.

## Protected Fabric Iris observatory

The evolution dashboard now contains a read-only **MatrixFlow Fabric Iris**. It is a visual inspection point inside the world: the nucleus represents the protected control-plane boundary, while the surrounding indicators expose run evidence for worker quorum, routed communications, replica agreement, integrity receipts and controller generation.

The world agents may read the Iris telemetry. They have no mutation interface to the controller, transport configuration or Iris state. The diagram is an observability view, not a control panel.

### What the Iris measures

- Registered worker identities and worker inventory receipts.
- Verified directed routes from the live overlay.
- Primary/replica tile comparisons and replica fallback selections.
- SHA-256-verified tile result counts.
- Controller generation and degraded-generation indicator.
- Storage and failover qualification boundaries.

### Storage truth and recovery boundaries

GitHub-hosted runners have ephemeral per-runner disks. The workflow's uploaded report/dashboard is a GitHub Actions artifact subject to its retention policy. Independent worker recomputation and SHA-256 comparison provide **task-level redundancy**; this is not block-level RAID and does not establish a physical RAID controller, shared disk array, or persistent backup volume.

The Iris explicitly reports physical RAID as not provisioned/not claimed. A future durable storage stage should add a separately managed object store or persistent host, versioned manifests, replicated chunks, periodic restore drills and retention verification. Only after that should a storage layer be labelled RAID-like or durable backup.

The current live overlay qualifies worker registration, authenticated routed communications and task replica selection. It does not yet qualify controller-process failover, durable in-flight task queues or automatic warm-standby promotion. Those remain explicit engineering gates, not inferred from the replica counters.

### Latest integration files

- experiments/three_civilizations/fabric_iris.py — protected evidence-backed telemetry model and self-test.
- experiments/three_civilizations/evolution_dashboard_template.html — 3D world and Fabric Iris visual observatory.
- experiments/three_civilizations/live_fabric16.py — attaches actual run telemetry to the world/report.
- .github/workflows/matrixflow-live-overlay-16.yml — includes Iris preflight self-test and is manually dispatched to avoid repeatedly queuing 17-job cohorts on every source edit.

To qualify this exact revision, manually dispatch the workflow on branch matrixflow-three-civilizations-demo. The earlier snapshot cohort and later live-overlay runs are separate evidence; neither should be treated as proof that this latest Iris-integrated revision has passed until its own workflow run completes.
