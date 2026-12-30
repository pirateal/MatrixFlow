# MatrixFlow Agent World — voxel runtime v2

A live Python-backed voxel-world prototype with a user command panel, agent motion, consensus, events and shared world state.

## Start
Windows: run `start-world.bat`, then open http://localhost:8765.
Ubuntu: `python3 experiments/agent-world/server.py`.

## Commands
- `build research pavilion` — start a consensus round and build the shared pavilion.
- `consensus` — restart the default consensus round.
- `clear` — reset the voxel world.

Commands are bounded world operations; the browser has no shell or arbitrary code execution.

## Current milestone
- Live API rather than static sample JSON.
- Five autonomous specialist roles with visible movement and state transitions.
- Shared voxel grid, majority consensus, event feed, task board and human command API.
- Pavilion assembled from individual small voxel blocks.

## Honest cluster status
This is an autonomous simulation prototype. The five role workers currently run as deterministic in-process workers. They are **not LLM coding agents and not five separate GitHub-hosted runners**. The previous live-host workflow was cancelled and did not establish a distributed cluster. Do not present the avatars as remote LLMs.

The next cluster stage needs a persistent authenticated coordinator/broker reachable by worker runners, durable shared state, reconnect/leases/heartbeats, and configured model endpoint credentials. Target: one coordinator plus four or five independent specialist runners and a separate Director role. Prove each worker with registration, heartbeat, task claim and result submission before marking it online.

## Safety
No arbitrary shell, secrets, external network exposure or repository writes from the world UI. Agent code changes must remain isolated and require human review; no merge to main without approval.
