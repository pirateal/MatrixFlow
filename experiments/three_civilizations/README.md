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
