# MatrixFlow HyperCloud External AI Gateway

**Status:** API gateway implementation added; local unit qualification and live deployment are separate gates.

This service lets an external AI agent submit bounded tasks to an already-running
MatrixFlow hardware pool. It shares the pool controller's SQLite database, so
workers continue to register, heartbeat, claim leases and return results over
the existing authenticated reverse-link/Mux fabric.

## Exposed interface

- `GET /health` — minimal liveness response.
- `GET /v1/resources` — authenticated online worker inventory and task counts.
- `POST /v1/tasks` — authenticated task submission; returns HTTP 202 and task ID.
- `GET /v1/tasks/{task_id}` — authenticated status/result polling.

Allowed task capabilities: `system.inspect`, `fp4.vector_add`, and
`mandelbrot.tile`. Payloads are limited to 64 KiB, task retries to three,
and the API has an eight-active-task admission limit. Resource constraints are
allowlisted to architecture and minimum L3 cache. No shell, arbitrary Python,
host filesystem, generic TCP proxy, or direct worker listener is exposed.

## Run beside the controller

Python standard library only; no pip packages are required.

Use the **same** database path as the running `pool_fabric.py` controller.
The API must not create a separate database, or it will not see the controller's
workers and tasks.

```bash
export MATRIXFLOW_POOL_DB=/var/lib/matrixflow/pool.sqlite3
export MATRIXFLOW_HYPERCLOUD_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
python3 experiments/hardware_pool/hypercloud_api.py --host 127.0.0.1 --port 8765
```

The token must be stored as a protected secret and shared out-of-band with the
intended AI client. Do not commit it, put it in a workflow artifact, or send it
in a URL/query string. Bind to loopback and place the service behind an
authenticated HTTPS ingress. Do not expose port 8765 directly to the Internet.

## Example client requests

```bash
curl -H "Authorization: Bearer $HYPERCLOUD_API_TOKEN" \
  https://YOUR_AUTHENTICATED_HOST/v1/resources

curl -X POST https://YOUR_AUTHENTICATED_HOST/v1/tasks \
  -H "Authorization: Bearer $HYPERCLOUD_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"capability":"fp4.vector_add","payload":{"a":[1,2,15],"b":[3,4,1]}}'
```

Poll the returned `poll` path until `status` is `completed` or `failed`.
Claude can use this interface through a client/tool integration that supports
authenticated HTTP requests; a URL alone does not grant Claude network access
or credentials.

## External ingress

Cloudflare Tunnel is the preferred deployment path because the origin can
remain loopback-only and requires no inbound firewall port. Configure Cloudflare
Access/service-token policy before publishing the route. The tunnel hostname
is not an API credential. A public hostname without an Access policy or valid
bearer-token validation is not an acceptable deployment.

## Deployment qualification boundary

The GitHub-hosted MatrixFlow workers and controller used in qualification are
ephemeral. A successful CI run does not create an always-on public server or a
permanent hostname. Production use requires an always-on controller host,
the same durable pool database used by its controller, connected workers, and
a configured HTTPS ingress. Keep external API access separate from administrator
SSH; never grant a guest AI unrestricted SSH or shell execution.
