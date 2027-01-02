# MatrixFlow HyperCloud MCP endpoint

**Status:** MCP adapter implemented; CI qualification and persistent deployment are still required.

The adapter exposes MatrixFlow HyperCloud to MCP-compatible clients over
Streamable HTTP at `/mcp`. It shares the controller SQLite database and calls
the same bounded `Gateway` implementation as the REST API.

## Tools exposed to Claude

- `matrixflow_list_workers` — online CPU worker inventory.
- `matrixflow_submit_task` — submit one of `system.inspect`,
  `fp4.vector_add`, or `mandelbrot.tile`.
- `matrixflow_get_task` — poll task status and retrieve its result.

There is no shell execution, arbitrary Python, host filesystem access, generic
TCP proxy, SSH, or worker listener exposed.

## Run beside the controller

Use the exact same durable SQLite database file as `pool_fabric.py`. Keep
both tokens in a secret manager or protected environment; do not commit them.

```bash
export MATRIXFLOW_POOL_DB=/var/lib/matrixflow/pool.sqlite3
export MATRIXFLOW_HYPERCLOUD_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
export MATRIXFLOW_HYPERCLOUD_MCP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
python3 experiments/hardware_pool/hypercloud_mcp.py --host 127.0.0.1 --port 8766
```

The MCP endpoint is `http://127.0.0.1:8766/mcp` locally. The health endpoint
is `/health`. For internet use, publish it only through a persistent HTTPS
ingress such as a named Cloudflare Tunnel connected to an always-on controller
host. Do not expose port 8766 directly.

Optional browser-origin allowlist:
`MATRIXFLOW_HYPERCLOUD_ALLOWED_ORIGINS=https://trusted-client.example`.
Requests without an Origin header are suitable for server-to-server MCP
clients; any supplied Origin must be explicitly allowed.

## Claude connection

For a Claude client that supports remote MCP servers, configure the deployed
HTTPS endpoint (for example `https://YOUR_HOST/mcp`) and provide the
`MATRIXFLOW_HYPERCLOUD_MCP_TOKEN` as its bearer authorization token. Exact
connection UI and authentication support depend on the Claude product and
account. A URL and token do not make the service reachable unless the host and
HTTPS ingress are running.

## Deployment gates still outstanding

1. Run x86-64 and ARM64 CI tests for the REST API and MCP adapter.
2. Add multi-client credential issuance, per-client revocation and task
   ownership before inviting external users.
3. Provision an always-on controller host with durable storage and connected
   workers.
4. Configure and verify a stable HTTPS hostname and ingress policy.
5. Test the actual remote Claude connection, tool discovery, task submission,
   and result retrieval end to end.

GitHub-hosted Actions runners are temporary and cannot be used as the permanent
controller. Do not give out a Quick Tunnel URL from a completed workflow run.
