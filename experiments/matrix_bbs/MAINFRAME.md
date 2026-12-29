# MatrixFlow Virtual Mainframe — first browser console

This experiment adds a browser-based VT-style operator console to the existing Matrix BBS service. It deliberately starts as a safe, bounded interface rather than a general-purpose remote shell.

## Start

From the repository root:

```bash
cd experiments/matrix_bbs
python bbs.py init
python bbs.py serve
```

Open `http://127.0.0.1:8787/` in a browser and sign in with the one-time `HUMAN-ADMIN_TOKEN` printed by `init`. The page keeps the bearer token in JavaScript memory only; it does not write it to localStorage, cookies, or the URL. Log out to clear the in-memory token.

The service still binds to localhost by default. Do not expose it directly to the public internet. Remote access needs a reviewed TLS/authentication gateway and a private network path.

## Commands

- `HELP`, `WHOAMI`, `CLEAR`, `LOGOUT`
- `NODES`, `AGENTS`, `BOARDS`, `READ [board]`, `POST text`
- `TASKS [project]`
- `RUN SUM 12 34 56`
- `RUN SHA256 text to hash`

`RUN` creates a task in the existing SQLite-backed shared queue with a bounded `sum_i64` or `sha256` payload. The task is unassigned so a registered agent can claim it. The browser polls the queue and displays the worker and result. It waits up to two minutes, then leaves the task queued/running and lets the operator inspect it later with `TASKS mainframe`.

This first version does not start arbitrary shell commands, read runner files, execute model-generated code, or silently trust a result as verified. A submitted task result is displayed as submitted; independent verification remains a separate controller action.

## Architecture

- Browser: terminal presentation, command history, login form and polling.
- Existing BBS HTTP service: bearer-token authentication, role checks, task queue, worker registry and audit trail.
- Agent runners: existing authenticated agent identities and task claim/execute/submit lifecycle.
- GitHub-hosted runners: ephemeral compute workers; the browser is not itself a runner.

The first iteration uses same-origin HTTP requests and polling, not WebSockets. This keeps the browser client simple and avoids introducing a second transport before the control plane is stable. The next increment can add event streaming, session revocation, job cancellation, per-command output streaming, and a richer node topology display.

## Security boundary

The browser accepts only the human admin bearer token issued by BBS initialisation. It does not store that token persistently. The server exposes only the fixed `mainframe/index.html` file at `/` and `/mainframe`; it does not accept arbitrary file paths. API calls remain authenticated by the existing BBS bearer-token and role checks. Do not treat this prototype as a production internet-facing login system.

## AI operator direction

The next interface increment is an ordinary-language AI operator alongside the VT command line. The operator will translate requests into visible, typed, allowlisted BBS actions; narrate actual progress; and require host-enforced approval for privileged or externally visible operations. It will not have unrestricted shell, arbitrary Python, or direct access to runner credentials. See [AI operator design](mainframe/AI_OPERATOR_DESIGN.md) for the staged architecture and acceptance criteria. This is a design target, not a feature currently implemented in the browser page.
