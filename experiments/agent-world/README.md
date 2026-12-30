# MatrixFlow Agent World — v1

A browser-rendered 3D Research Village with a lightweight Python server.

## View it on a GitHub-hosted runner (no local installation)

1. Open the repository's Actions page:
   https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-agent-world-live.yml
2. Select **MatrixFlow Agent World — Live Runner Host**.
3. Click **Run workflow**.
4. Open the new run and find **Open the live 3D world** in its Summary.
5. Open that HTTPS address in Chrome or Edge.

The URL is a temporary Cloudflare Quick Tunnel connected to the Python
server on a GitHub-hosted Ubuntu runner. It remains available while the job is
active (up to the configured runner time limit). Starting another run cancels
the previous hosting session.

The temporary URL is publicly reachable by anyone who has it. The current
server exposes only read-only demo state and static viewer files. It has no
command execution, credentials, task mutation or write API. Do not put secrets
or private data in the demo state.

## Local development option

On Windows, run `experiments\\agent-world\\start-world.bat`, then open
http://localhost:8765. Or run:

```bat
python experiments\\agent-world\\server.py
```

The browser loads Three.js from jsDelivr, so internet access is required.

## Current contents

- Island, paths, headquarters, four agent workspaces and communications hub.
- Five agent identities: Director, Architect, Engineer, Artist, Tester.
- Agent roster, task board and activity feed.
- Read-only JSON endpoints: `/api/health` and `/api/state`.

## Honest status

The page displays a **DEMO MODE** banner. Avatars and tasks are sample state.
No LLM is running and no GitHub worker agent is attached yet. The live-host
workflow hosts the viewer and demo API only; it does not launch the five
coding agents yet.

## Next integration stages

1. Connect world state to Matrix BBS and persist identities, messages, task
   ownership and events.
2. Add the independent World Director with policy checks and human approvals.
3. Add real model/CLI adapters and separate runner workspaces.
4. Stream authenticated heartbeats, movement and events into the 3D scene.
5. Replace the temporary public quick tunnel with durable authenticated
   Cloudflare hosting after access policy and credentials are configured.

## Security boundary

The viewer is read-only. It does not accept shell commands, model prompts,
credentials, arbitrary workflow dispatches or file writes. The Director cannot
override human approval requirements.
