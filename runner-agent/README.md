# MatrixFlow Two-Runner OpenCode Agent Network

This experiment starts two independent GitHub-hosted Ubuntu workers. Each worker downloads and runs its own \`lfm2.5:8b\` Ollama model, verifies a structured function call, and exposes an authenticated OpenAI-compatible API through a Cloudflare Quick Tunnel.

## What is launched

- \`agent-a\`: independent Ubuntu runner, Ollama model, gateway, API key and Cloudflare hostname.
- \`agent-b\`: independent Ubuntu runner, Ollama model, gateway, API key and Cloudflare hostname.
- Both jobs run in parallel and remain alive until cancelled or the hosted-runner time limit is reached.
- Each API supports \`GET /v1/models\` and \`POST /v1/chat/completions\`, including OpenAI-style function/tool-call responses and SSE response framing.
- API requests require \`Authorization: Bearer <per-agent-key>\`. Only \`GET /health\` is unauthenticated.
- The gateway does not execute tools or expose a shell. OpenCode remains the tool executor and permission boundary on the user's computer.

## Launch

In GitHub, open Actions → **MatrixFlow Two-Runner OpenCode Agent Network** → **Run workflow**. Both workers start together.

Each job's Summary reports:
- its temporary \`https://....trycloudflare.com\` hostname;
- the OpenAI-compatible base URL ending in \`/v1\`;
- its one-time bearer API key;
- model, runner identity and tool-call smoke-test result.

Keep the run active while using the endpoints. Cancelling the workflow or reaching the hosted runner time limit stops both services. Quick Tunnel hostnames are temporary and change on a later run.

## Free Cloudflare Quick Tunnel and OpenCode streaming

No paid Cloudflare plan, named tunnel, custom domain, or Cloudflare account token is required. Each runner starts its own free Cloudflare Quick Tunnel and receives a temporary `https://....trycloudflare.com` URL.

Cloudflare Quick Tunnels are used as ordinary request/response HTTPS transport. To keep OpenCode's streaming interface compatible, run `local_opencode_adapter.py` on the user's computer: it sends a non-streaming Chat Completions request to the remote worker, then converts the completed response into OpenAI-compatible SSE locally. This keeps SSE off the Quick Tunnel connection.

When the GitHub Actions jobs are live, copy each worker's URL and bearer key from its private Actions Summary. Keep the workflow run active while using the endpoints. URLs and keys are temporary and rotate on each new run.

## OpenCode configuration

Start one local adapter per remote worker. Python 3 and `aiohttp` are required.

Windows CMD, in two separate terminal windows:

Agent A:
```bat
set MATRIXFLOW_REMOTE_URL=https://AGENT-A-HOST.trycloudflare.com
set MATRIXFLOW_REMOTE_KEY=PASTE_AGENT_A_KEY
set MATRIXFLOW_LOCAL_KEY=matrixflow-a-local
set MATRIXFLOW_LOCAL_PORT=8081
python runner-agent/local_opencode_adapter.py
```

Agent B:
```bat
set MATRIXFLOW_REMOTE_URL=https://AGENT-B-HOST.trycloudflare.com
set MATRIXFLOW_REMOTE_KEY=PASTE_AGENT_B_KEY
set MATRIXFLOW_LOCAL_KEY=matrixflow-b-local
set MATRIXFLOW_LOCAL_PORT=8082
python runner-agent/local_opencode_adapter.py
```

Install the adapter dependency once:
```bat
py -m pip install aiohttp
```

Configure OpenCode to use the two local adapters. This keeps remote worker bearer keys out of OpenCode's config; the adapters hold them in their process environment.

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "matrixflow-a": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "MatrixFlow Agent A",
      "options": {
        "baseURL": "http://127.0.0.1:8081/v1",
        "apiKey": "matrixflow-a-local"
      },
      "models": {
        "lfm2.5:8b": { "name": "LFM2.5 Agent A" }
      }
    },
    "matrixflow-b": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "MatrixFlow Agent B",
      "options": {
        "baseURL": "http://127.0.0.1:8082/v1",
        "apiKey": "matrixflow-b-local"
      },
      "models": {
        "lfm2.5:8b": { "name": "LFM2.5 Agent B" }
      }
    }
  }
}
```

Select `matrixflow-a/lfm2.5:8b` or `matrixflow-b/lfm2.5:8b`. OpenCode's normal local tool permission prompts remain in force. The remote gateway returns structured tool calls but never executes tools or exposes a remote shell.

