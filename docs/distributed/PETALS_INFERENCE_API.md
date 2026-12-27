# MatrixFlow Petals Inference API

This gateway keeps one Petals client, DHT connection, and distributed model alive
while it serves requests. It expects the two-worker BLOOM-560M deployment used
by `matrixflow-petals-two-peer.yml`: 24 transformer blocks across two peers.

## Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Gateway readiness and remote-block coverage |
| GET | `/workers` | Discovered Petals peers and assigned blocks |
| GET | `/metrics` | Number of requests and most recent generation metrics |
| POST | `/reset` | Close the current conversation KV cache and start a fresh one |
| POST | `/generate` | Generate a completion and return measured metrics |
| WebSocket | `/generate/stream` | Stream each generated token, followed by final metrics |

### HTTP example

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/workers

curl -sS http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The","max_new_tokens":32}'
```

Example response fields:

- `generated_text`, `generated_tokens`
- `generation_seconds`, `time_to_first_token_seconds`
- `end_to_end_tokens_per_second`
- `decode_only_tokens_per_second`
- `decode_step_seconds`, `workers`, `remote_blocks`

The end-to-end rate includes the first token and prompt prefill. The decode-only
rate excludes the first step and estimates steady-state autoregressive decode.
Both rates include model execution and inter-worker transport; neither is a
pure network throughput measurement.

### WebSocket message format

Connect to `ws://127.0.0.1:8000/generate/stream`, then send one JSON request:

```json
{"prompt":"The","max_new_tokens":32}
```

The server sends one `{"type":"token", ...}` event per token and a final
`{"type":"complete","result":{...}}` event containing the aggregate metrics.
Errors are returned as `{"type":"error","error":"..." }`.

## Run locally

Install the same pinned Petals CPU dependencies used by the workflow, plus:

```bash
python -m pip install fastapi==0.103.2 uvicorn==0.34.0 pydantic==1.10.27 websockets==13.1
```

Set `MODEL_NAME`, `MF_DHT_PREFIX`, `MFC_STATIC_RELAY_ADDRESSES`, and the
expected worker/block settings to match the running peers, then start:

```bash
MFC_API_HOST=127.0.0.1 MFC_API_PORT=8000 \
  python experiments/petals-eight-worker/petals_api_gateway.py
```

The process waits for all 24 remote blocks before declaring the API ready.
Generation requests are serialized because they share one distributed model
client and its routing manager. The gateway keeps one Petals inference/KV session
open across requests, so requests form one conversation and do not repeatedly
open and close remote RPC streams. Use `POST /reset` to start a fresh conversation.
The shared context has a finite KV capacity (64 tokens by default); when it is
full, reset the conversation before sending more text.

## GitHub Actions runner limitation

The two-peer workflow runs the API on the client runner and exercises it over
loopback. GitHub-hosted runners do not provide a stable inbound address or
persistent service lifetime after the job ends. Therefore this workflow proves
the HTTP/WebSocket API and real two-peer token generation inside the job, but
does not create a public endpoint that can be contacted from a separate
computer. For remote interactive use, deploy this gateway on a persistent
machine reachable over a private network or place it behind an authenticated
tunnel/reverse proxy. Do not expose this unauthenticated development gateway
directly to the public Internet.
