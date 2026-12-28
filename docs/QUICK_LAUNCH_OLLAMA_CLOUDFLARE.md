# Quick-launch Ollama API through Cloudflare

## Purpose

MatrixFlow can launch a temporary, CPU-only Ollama inference server on one GitHub Actions Linux runner and publish it to the internet through a Cloudflare Quick Tunnel. This is intended for short-lived development, API integration, and remote client testing without provisioning a permanent server or configuring a Cloudflare account.

Workflow: [MatrixFlow AI Resource Machine](../.github/workflows/matrixflow-ollama-chat.yml)

## Launch

1. Open **Actions** in the MatrixFlow GitHub repository.
2. Select **MatrixFlow AI Resource Machine**.
3. Select **Run workflow**.
4. Choose a runner label (default: `ubuntu-24.04`).
5. Choose `auto` for RAM-based model selection, or enter an Ollama model tag.
6. Start the workflow and open its run summary.

The workflow starts one Linux runner. It inventories the visible CPU, RAM, cache, NUMA and storage information, runs short CPU/memory benchmarks, installs Ollama, downloads and preloads the selected model, runs inference/tool-call smoke tests, starts the HTTP/WebSocket gateway, and opens a Cloudflare Quick Tunnel.

The workflow also uploads a `matrixflow-ai-runner-inventory` artifact (14-day retention) containing hardware and benchmark reports.

## Automatic model selection

The selection is based on available RAM reported by the runner at probe time:

| Available RAM | Default model | Context setting |
|---:|---|---:|
| 256 GiB or more | `qwen3.5:122b` | 65,536 |
| 80–256 GiB | `qwen3.5:35b` | 32,768 |
| 48–80 GiB | `qwen3.5:27b` | 32,768 |
| 24–48 GiB | `qwen3.5:9b` | 16,384 |
| Under 24 GiB | `qwen3.5:4b` | 8,192 |

An explicit model input overrides the automatic model choice. Ollama is configured for CPU execution on this workflow; the runner's visible GPU is recorded in the inventory but is not used to claim GPU acceleration. All visible logical CPUs are assigned as Ollama threads.

## Find the live endpoints

After the **Start Cloudflare Quick Tunnel** step completes, open the run's **Summary**. It prints the current temporary hostname and these endpoint paths:

| Service | URL |
|---|---|
| Browser chat | `https://<hostname>.trycloudflare.com/` |
| Health and configuration | `https://<hostname>.trycloudflare.com/health` |
| Model list | `https://<hostname>.trycloudflare.com/v1/models` |
| OpenAI-compatible chat | `https://<hostname>.trycloudflare.com/v1/chat/completions` |
| WebSocket streaming | `wss://<hostname>.trycloudflare.com/ws` |
| Browser SSE chat | `https://<hostname>.trycloudflare.com/api/chat` |

Replace the example hostname with the exact hostname printed in that workflow run. The Quick Tunnel hostname is generated at launch; it is not a permanent address.

### Health check

```bash
curl https://<hostname>.trycloudflare.com/health
```

The response reports the model, CPU thread count, context setting and API paths.

### OpenAI-compatible HTTP request

The gateway implements a non-streaming OpenAI-compatible `POST /v1/chat/completions` endpoint and `GET /v1/models`. Example:

```bash
curl https://<hostname>.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model-reported-by-v1-models",
    "messages": [
      {"role": "user", "content": "Explain CPU cache locality in one sentence."}
    ]
  }'
```

The response includes OpenAI-style `choices` and `usage` fields, plus a MatrixFlow `matrixflow.tokens_per_second` measurement when Ollama reports generation timing. The gateway uses the model configured for that runner; the model field in a request does not select a different model.

### Function/tool calling

Send OpenAI-style function definitions in the `tools` array to `/v1/chat/completions`. The gateway translates function schemas to Ollama's tool format and translates returned tool calls into OpenAI-style `tool_calls`.

The gateway returns the model's requested function call; it does **not** execute the caller's function. Your application is responsible for validating and executing the requested tool, then sending the tool result in a follow-up message. Treat tool arguments as untrusted model output.

### WebSocket protocol

Connect to `wss://<hostname>.trycloudflare.com/ws`.

On connection, the server sends a ready message similar to:

```json
{"type":"ready","model":"<selected-model>","protocol":"ollama-chat-json-stream"}
```

Send a JSON message with a non-empty `messages` array. An optional `tools` array uses OpenAI-style function definitions:

```json
{
  "messages": [
    {"role": "user", "content": "Call get_status with detail set to cpu inventory."}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_status",
        "description": "Return runner status",
        "parameters": {
          "type": "object",
          "properties": {"detail": {"type": "string"}},
          "required": ["detail"]
        }
      }
    }
  ]
}
```

The WebSocket streams newline-delimited Ollama chat JSON objects as individual WebSocket text messages. Inspect `message`, `message.tool_calls`, and the final `done` flag. Send `{"type":"ping"}` to receive a pong response. This is an Ollama-native streaming payload protocol over WebSocket, not the OpenAI Realtime API or OpenAI's WebSocket protocol.

## Benchmarks and validation

Before exposing the endpoint, `runner-chat/benchmark.py` performs:

- A short text-generation request and records prompt tokens, generated tokens, wall time and Ollama-reported generation tokens/second.
- A function-calling smoke test that asks the model to call a synthetic `get_runner_status` function and records whether a tool call was returned.

Results are written to `runner-inventory/ollama-benchmark.json` and `runner-inventory/ollama-benchmark.md`, then included in the uploaded runner inventory artifact. The tool test verifies that the model emits a function call; it does not execute the function. Benchmark numbers describe that particular runner, model, context and run; they are not a general performance guarantee.

## Runtime and security limits

- **Temporary service:** the GitHub-hosted runner exists only while the workflow job is running. The job has a 350-minute timeout. Cancelling the run, reaching its timeout, or losing the runner stops the API and tunnel.
- **Temporary hostname:** Cloudflare Quick Tunnel creates a random `trycloudflare.com` hostname. It can change on every launch.
- **No authentication:** this test gateway currently has no API key, login, allowlist or per-client authorization. Anyone who obtains the public URL can send requests and consume runner resources.
- **No sensitive data:** do not submit credentials, private prompts, personal information or confidential files. Do not use this as a production endpoint.
- **Tool safety:** a tool call is a model-generated request, not authorization. The client must authenticate the user, validate arguments and enforce an allowlist before executing any tool.
- **Concurrency:** the workflow uses a concurrency group with cancellation enabled. Starting another run in the same group cancels the previous run.
- **Rate/resource limits:** this is a shared, temporary GitHub-hosted runner and is not designed for sustained public traffic or multiple production clients.

For a longer-lived or sensitive service, add authentication and request limits, restrict ingress, and deploy to infrastructure you control before exposing it.

## Implementation map

- `.github/workflows/matrixflow-ollama-chat.yml` — provisions the runner, installs Ollama, runs tests, starts the gateway and Cloudflare Quick Tunnel, and keeps the job alive.
- `runner-machine/probe.py` — hardware inventory and automatic model/context selection.
- `runner-chat/server.py` — browser chat, health/model routes, OpenAI-compatible HTTP endpoint and WebSocket bridge.
- `runner-chat/benchmark.py` — token-throughput and tool-call smoke tests.
- `runner-inventory/` — generated reports uploaded as a workflow artifact.

This is a quick-launch development bridge from a GitHub Actions CPU runner to Ollama clients over HTTPS and WebSocket. It is separate from MatrixFlow's distributed CPU fabric and does not, by itself, distribute inference across runners.
