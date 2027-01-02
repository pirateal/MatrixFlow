# HyperCloud AI Resource Gateway

## Status

This branch contains an authenticated, bounded MCP and REST gateway over the
existing SQLite-backed MatrixFlow hardware pool. The gateway is deliberately
not a remote shell and does not execute arbitrary Python, commands, or uploaded
code.

The temporary Cloudflare session workflow can expose an MCP URL for up to
350 minutes. Its current pool database is created on that ephemeral GitHub
runner, so the endpoint is a connectivity/demo endpoint until a persistent
controller and its workers are attached. Do not interpret a healthy MCP
endpoint as proof that workers are connected.

## Current interfaces

### MCP Streamable HTTP

Run:

```bash
export MATRIXFLOW_POOL_DB=/var/lib/matrixflow/pool.sqlite3
export MATRIXFLOW_HYPERCLOUD_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export MATRIXFLOW_HYPERCLOUD_MCP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
python experiments/hardware_pool/hypercloud_mcp.py --host 127.0.0.1 --port 8766
```

The remote MCP endpoint is `https://<trusted-ingress>/mcp`. Configure the AI
client with HTTP Bearer authentication using the value of
`MATRIXFLOW_HYPERCLOUD_MCP_TOKEN`. Keep the token private and rotate it if
exposed.

Tools:

- `matrixflow_list_workers`: list online workers and hardware inventory.
- `matrixflow_submit_task`: enqueue one bounded task.
- `matrixflow_get_task`: poll task status and result.

The only task capabilities currently exposed are:

- `system.inspect`
- `fp4.vector_add`
- `mandelbrot.tile`

No shell, arbitrary code, file access, credential access, provider billing
operations, or cloud-account provisioning is exposed.

### REST API

Run:

```bash
python experiments/hardware_pool/hypercloud_api.py --host 127.0.0.1 --port 8765
```

Authenticated routes:

- `GET /v1/resources`
- `POST /v1/tasks`
- `GET /v1/tasks/{task_id}`

Public route:

- `GET /health` (returns only minimal service health)

Use `Authorization: Bearer $MATRIXFLOW_HYPERCLOUD_API_TOKEN` for REST calls.

## Connect the gateway to a real worker pool

The API/MCP process and the pool controller must point to the **same**
`MATRIXFLOW_POOL_DB` file. The existing `pool_fabric.py controller` owns worker
registration, heartbeat, task leases, result validation and recovery over
MatrixFlow's authenticated reverse-link fabric. The MCP gateway is a separate
read/write client of that durable SQLite database.

For a persistent deployment:

1. Choose a persistent Linux controller host (Ubuntu x86-64 or ARM64).
2. Place the SQLite database on persistent local storage and back it up.
3. Start the existing pool controller and the MCP/REST processes with the same
   database path.
4. Connect workers using the existing outbound authenticated MatrixFlow
   reverse-link protocol. Do not expose worker listeners directly.
5. Put only the MCP listener behind a trusted HTTPS ingress such as a named
   Cloudflare Tunnel. Bind the local MCP listener to loopback.
6. Supply the AI with the MCP URL and a dedicated MCP bearer token.

The short-lived GitHub Actions Quick Tunnel is for testing only. It produces a
temporary random hostname and is terminated when the workflow ends. It is not
a persistent service address.

## Security and resource policy

- MCP and REST use separate bearer tokens.
- Tokens must contain at least 32 characters and should be generated randomly.
- The gateway binds to loopback by default.
- Responses use `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
- Request bodies are capped at 64 KiB.
- Capabilities and hardware requirements are allowlisted.
- Task retries are bounded; the gateway caps queued plus leased tasks at eight.
- Worker identity is bound by the existing authenticated Mux source, not a
  caller-supplied worker ID.
- Do not place provider credentials in the MCP environment or expose them to
  the model.

## Free-only policy boundary

This initial gateway does not provision cloud resources. It can use workers
already connected to the MatrixFlow pool. It therefore cannot accidentally
create a paid VM, but it also cannot yet discover or acquire OCI, AWS, Google,
or Azure resources.

Provider acquisition must be added only behind an independent default-deny
free-resource policy that rejects unknown pricing, paid SKUs, exhausted quotas,
and promotional-credit usage. The model must not be able to override that
policy. Until those adapters and provider-side safeguards are qualified, do
not advertise autonomous cloud provisioning as implemented.

## Validation

Run the standard-library tests:

```bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

The GitHub Actions workflow
`.github/workflows/matrixflow-hypercloud-api.yml` runs the API and MCP tests
on Ubuntu x86-64 and ARM64.

The Cloudflare session workflow is
`.github/workflows/matrixflow-hypercloud-cloudflare-session.yml`. Its private
one-day artifact contains the temporary MCP token. Do not publish that artifact
or paste the token into public issues, logs, or repository files.
