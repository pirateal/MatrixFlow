# MatrixFlow Agent World — v1

A browser-rendered 3D Research Village with a lightweight local Python server.
The first milestone is a **visual shell and API contract**, not a claim that
five autonomous agents are already connected.

## View the world on Windows

1. Install Python 3.10+ if it is not already installed.
2. From the repository root, double-click `experiments\agent-world\start-world.bat`.
3. Open **http://localhost:8765** in Chrome or Edge.
4. Drag to orbit, scroll to zoom, right-drag to pan. Select an avatar or its
   roster entry to inspect its role and current placeholder task.

The browser loads Three.js from jsDelivr, so the first load requires internet
access. The Python server itself uses only the standard library.

## Run from a terminal

```bat
python experiments\agent-world\server.py
```

Then open http://localhost:8765.

## Current contents

- Island, paths, headquarters, four agent workspaces and communications hub.
- Five distinct avatar identities: Director, Architect, Engineer, Artist, Tester.
- Agent roster, task board and activity feed.
- Read-only JSON endpoints: `/api/health` and `/api/state`.

## Honest status

The page displays a **DEMO MODE** banner. The avatar positions and task board
are sample state returned by the local server. No LLM is running, no GitHub
runner is attached, and no task is being executed by these avatars yet.

## Next integration stages

1. Connect the state adapter to the existing Matrix BBS service and persist
   agent identities, messages, task ownership and events.
2. Add the independent World Director with a policy gate and human approvals.
3. Add real model/CLI adapters and separate runner workspaces.
4. Stream authenticated agent heartbeats, movement and events into the scene.
5. Add a hosted read-only viewer after the control plane and access policy are
   ready. Do not expose the local development server directly to the internet.

## Security boundary

The viewer is read-only. It does not accept shell commands, model prompts,
credentials, arbitrary workflow dispatches or file writes. The Director may
coordinate work but cannot override human approval requirements.
