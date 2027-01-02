# HyperCloud AI Resource Gateway

## Status

The branch contains an authenticated REST API and MCP Streamable HTTP gateway
over MatrixFlow's SQLite-backed hardware pool. It is not a remote shell and
does not execute arbitrary Python, commands, or uploaded code.

The live eight-worker workflow starts:
- Four Ubuntu x86-64 workers.
- Four Ubuntu ARM64 workers.
- One controller and shared SQLite pool database.
- One authenticated MCP endpoint behind a temporary Cloudflare Quick Tunnel.

The workflow verifies that all eight workers register and that an FP4 vector
addition submitted through MCP completes with an exact SHA-256 result. The
endpoint and worker cohort can remain live for up to 350 minutes, then the
GitHub-hosted runners and temporary hostname are destroyed.

## Enable a private AI login

The MatrixFlow repository is public, so never publish a bearer token in a
workflow artifact, log, issue, commit, or repository file.

1. Generate a token locally:

   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```

2. In GitHub, open **pirateal/MatrixFlow → Settings → Secrets and variables →
   Actions → New repository secret**.
3. Name the secret exactly `MATRIXFLOW_HYPERCLOUD_MCP_TOKEN` and paste the
   generated value.
4. Keep the same value in your password manager or AI client's secure
   credential store. The workflow reads it as a secret and never uploads it.
5. After the secret is saved, trigger the live workflow by pushing a commit
   touching this document or
   `.github/workflows/hypercloud-ai-gateway-eight-worker.yml` with commit
   message containing `[start-hypercloud-gateway]`. The workflow job is
   deliberately gated on that marker so normal development pushes do not
   allocate runners.

The workflow summary and the non-secret `hypercloud-live-ai-endpoint` artifact
provide the temporary MCP URL. Configure your AI client with that URL and the
bearer token you generated. Do not use tokens from old temporary-session
artifacts; those sessions have been retired.

## MCP Streamable HTTP

For a persistent Linux controller, run:

```bash
export MATRIXFLOW_POOL_DB=/var/lib/matrixflow/pool.sqlite3
export MATRIXFLOW_HYPERCLOUD_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export MATRIXFLOW_HYPERCLOUD_MCP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
python experiments/hardware_pool/hypercloud_mcp.py --host 127.0.0.1 --port 8766
```

The remote endpoint is `https://<trusted-ingress>/mcp`. Configure the AI
client with HTTP Bearer authentication. Keep the token private and rotate it
if exposed.

Available MCP tools:

- `matrixflow_list_workers`: list online workers and hardware inventory.
- `matrixflow_submit_task`: enqueue one bounded task.
- `matrixflow_get_task`: poll task status and result.

Currently exposed task capabilities:

- `system.inspect`
- `fp4.vector_add`
- `mandelbrot.tile`

No shell, arbitrary code, file access, credential access, provider billing
operations, or cloud-account provisioning is exposed.

## REST API

Run:

```bash
python experiments/hardware_pool/hypercloud_api.py --host 127.0.0.1 --port 8765
```

Authenticated routes:

- `GET /v1/resources`
- `POST /v1/tasks`
- `GET /v1/tasks/{task_id}`

Public route:

- `GET /health` (minimal service health only)

Use `Authorization: Bearer $MATRIXFLOW_HYPERCLOUD_API_TOKEN` for REST calls.

## Controller and worker integration

The API/MCP process and pool controller must point to the **same**
`MATRIXFLOW_POOL_DB` file. The existing `pool_fabric.py controller` owns
worker registration, heartbeats, task leases, result validation and recovery
over MatrixFlow's authenticated reverse-link fabric. The MCP gateway is a
separate read/write client of that database.

For a persistent deployment:

1. Choose a persistent Linux controller host (Ubuntu x86-64 or ARM64).
2. Place the SQLite database on persistent local storage and back it up.
3. Start the pool controller and MCP/REST processes with the same database.
4. Connect workers using the existing outbound authenticated MatrixFlow
   reverse-link protocol. Do not expose worker listeners directly.
5. Put only the MCP listener behind a trusted HTTPS ingress such as a named
   Cloudflare Tunnel. Bind the local MCP listener to loopback.
6. Give the AI the MCP URL and dedicated bearer token.

The current live workflow uses a temporary Cloudflare Quick Tunnel and
ephemeral GitHub-hosted runners. It is a real multi-worker MCP integration
test, but not yet a permanent service address or a persistent controller.

## Security and resource policy

- MCP and REST use separate bearer tokens.
- Tokens must contain at least 32 random characters.
- MCP token comes from the repository secret; it is never included in an
  artifact or printed in logs.
- Gateway binds to loopback by default.
- Responses use `Cache-Control: no-store` and
  `X-Content-Type-Options: nosniff`.
- Request bodies are capped at 64 KiB.
- Capabilities and hardware requirements are allowlisted.
- Task retries are bounded; the gateway caps queued plus leased tasks at eight.
- Worker identity is bound by the authenticated Mux source, not caller input.
- Provider credentials are not placed in the MCP environment or exposed to
  the model.

## Free-only policy boundary

The live workflow uses public-repository GitHub-hosted runners and a temporary
Cloudflare Quick Tunnel. It does not provision cloud VMs or use promotional
cloud credits. Check the applicable GitHub account and service limits before
running long sessions.

This initial gateway does **not** yet autonomously acquire OCI, AWS, Google or
Azure machines. Provider acquisition must be added only behind an independent
default-deny free-resource policy that rejects unknown pricing, paid SKUs,
exhausted quotas and promotional-credit usage. The model must not be able to
override that policy.

## Validation

Run the standard-library tests:

```bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

- `.github/workflows/matrixflow-hypercloud-api.yml` tests the REST/MCP gateway
  on Ubuntu x86-64 and ARM64.
- `.github/workflows/matrixflow-eight-worker-pool.yml` qualifies the
  eight-worker pool and failover.
- `.github/workflows/hypercloud-ai-gateway-eight-worker.yml` runs the live
  authenticated MCP-to-eight-worker integration.
