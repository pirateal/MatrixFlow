# MatrixFlow Operator Task API

## Base URL and authentication

Use the current Swarm Deck dashboard origin with HTTPS. Every task operation requires:

```http
Authorization: Bearer <SWARM_OPERATOR_TOKEN>
```

The secret is configured in GitHub repository Actions secrets as `SWARM_OPERATOR_TOKEN`. It is shared with the protected Ubuntu desktop login. Do not put it in source code, browser local storage, issue comments or public workflow output.

Schema endpoint: `GET /api/v1/openapi.json`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/tasks?limit=25&status=queued` | List up to 100 recent tasks; optional status filter |
| GET | `/api/v1/tasks/{task_id}` | Inspect one task, its payload, worker, attempts and result |
| POST | `/api/v1/tasks` | Queue one allowlisted task |

Task status values are `queued`, `leased`, `completed` and `failed`.

## Submit FP4 vector addition

```bash
export MATRIXFLOW_API="https://<current-dashboard-host>"
read -rsp "Operator token: " SWARM_OPERATOR_TOKEN; echo
curl -fsS -X POST "$MATRIXFLOW_API/api/v1/tasks" \
  -H "Authorization: Bearer $SWARM_OPERATOR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"capability":"fp4.vector_add","payload":{"a":[1,15,3],"b":[2,1,12]}}'
```

The response is HTTP 202 and includes the assigned task ID and initial queue state. Poll the task:

```bash
curl -fsS "$MATRIXFLOW_API/api/v1/tasks/<task_id>" \
  -H "Authorization: Bearer $SWARM_OPERATOR_TOKEN"
```

A task is successful only when `status` becomes `completed`; inspect `result.output.values`, `carry_count` and `sha256`. Queue admission does not prove execution.

## Supported capabilities

### `fp4.vector_add`

Payload must contain exactly two equal-length arrays, `a` and `b`. Each entry must be an integer from 0 through 15. Length is 1–8192 cells. Worker output contains modulo-16 result cells, packed hexadecimal, SHA-256 and carry count.

### `system.inspect`

Payload must be an empty JSON object. The task returns the worker's reported hardware inventory. It does not run arbitrary diagnostics or commands.

## Limits and behaviour

- Request body: 2–65536 bytes.
- Queue admission: at most 100 queued tasks through this API at one time.
- Recent-task listing: 1–100 records.
- Retry attempts: 1–5, default 3.
- Task identifiers: 1–128 alphanumeric, dot, underscore, colon or hyphen characters.
- Duplicate task IDs return HTTP 409.
- Invalid capabilities or payloads return HTTP 400.
- Missing or invalid bearer token returns HTTP 401; if no operator secret is configured the endpoint returns HTTP 503.
- Queue saturation returns HTTP 429.
- Browser CORS supports Authorization and Content-Type headers; no cookie credentials are used.

## AI-agent integration

Provide the agent with the OpenAPI schema URL and operator token through its own secret manager. Give it permission to call only the documented endpoints. A safe agent loop is:

1. Submit an FP4 vector-add task.
2. Record the returned task ID.
3. Poll that task until completed or failed.
4. Validate the returned cells and checksum against locally computed expected values.
5. Record the workflow run, controller URL and task ID with the experiment report.

Do not give an AI agent the Ubuntu desktop credential when it only needs task submission. Inject the token at the HTTP client/tool layer; do not put it in prompts or model-visible transcripts.
