# MatrixFlow Workstation WebSocket Gateway

## Browser / desktop connection address

The workstation gateway's local default address is:

`ws://127.0.0.1:8766/ws`

For a remote browser, terminate TLS at a reverse proxy or Cloudflare Tunnel and
publish a hostname such as:

`wss://workstation.<your-domain>/ws`

That public hostname is a deployment value, not a live address created by this
repository change. A running controller and a configured DNS/tunnel route are
required before it can be connected to from outside the controller machine.

## Start the local gateway

Install the small WebSocket server dependency and start the service:

```bash
python3 -m pip install 'websockets>=12,<16'
PYTHONPATH=experiments/hardware_pool python3 experiments/hardware_pool/workstation_ws.py \
  --db /path/to/matrixflow-pool.sqlite3 \
  --workspace /path/to/matrixflow-workspace
```

On startup the service prints its URL and creates a random 48-byte-equivalent
URL-safe authentication token in `matrixflow-ws-token` with owner-only file
permissions where supported. Keep this token secret. The client must send the
first WebSocket message as JSON:

```json
{"type":"authenticate","token":"<contents of token file>"}
```

After the server replies with `authenticated`, send JSON requests:

```json
{"id":1,"op":"snapshot"}
{"id":2,"op":"nodes"}
{"id":3,"op":"jobs"}
{"id":4,"op":"files"}
{"id":5,"op":"ping"}
```

Each request returns a correlated JSON `result` or `error` message. The
gateway is deliberately read-only in this first stage: no terminal, shell,
file writes, package installation, task submission, or arbitrary command
execution is exposed over the socket.

## Network and security boundary

- Binds only to loopback (`127.0.0.1`) by default; non-loopback binds are
  rejected.
- Use Cloudflare Tunnel or a TLS reverse proxy to publish remote access. The
  externally visible URL must use `wss://`.
- Keep the token out of URLs, browser source code, logs, and Git.
- The worker reverse-link WebSocket endpoint (`/mfrpc`) is a separate
  machine-to-machine transport and is not the browser workstation API.
- The gateway currently reads the controller's SQLite pool database and local
  workspace. It does not yet provide shared remote filesystem semantics.

## Next steps

1. Add short-lived user sessions / token rotation and browser login.
2. Add event streaming for worker heartbeats, job state and terminal output.
3. Implement a restricted PTY service with explicit per-session authorization,
   time limits, process limits and audit logs.
4. Add file upload/download with workspace-root confinement and checksums.
5. Configure the actual Cloudflare hostname and verify a remote `wss://`
   connection from outside the controller network.
