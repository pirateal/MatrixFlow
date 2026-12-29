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

## Cloudflare setup required for OpenCode

Cloudflare Quick Tunnels are useful for a quick HTTP smoke test, but Cloudflare documents that Quick Tunnels do not support Server-Sent Events (SSE). OpenCode sends streamed Chat Completions requests, so the Quick Tunnel fallback is **not sufficient for OpenCode**. Use two named Cloudflare Tunnels for the actual OpenCode connection.

1. In the Cloudflare dashboard, create two separate named tunnels.
2. For each tunnel, configure one public hostname and route it to `http://localhost:8080`. Use a different hostname for each worker, for example `agent-a.your-domain.example` and `agent-b.your-domain.example`.
3. Copy each tunnel's run token.
4. In GitHub → MatrixFlow → Settings → Secrets and variables → Actions, add these repository **secrets**:
   - `CLOUDFLARE_AGENT_A_TUNNEL_TOKEN`
   - `CLOUDFLARE_AGENT_B_TUNNEL_TOKEN`
5. Add these repository **variables** (hostname only; no scheme):
   - `MATRIXFLOW_AGENT_A_HOSTNAME`
   - `MATRIXFLOW_AGENT_B_HOSTNAME`
6. Rerun **MatrixFlow Two-Runner OpenCode Agent Network**.

The workflow selects the matching named tunnel token and hostname for each matrix worker. If the tunnel secrets are absent, it falls back to Quick Tunnels for non-streaming API smoke tests only. A Cloudflare tunnel run token is not the same as the MatrixFlow API bearer key.

## OpenCode configuration

Set the two API keys as environment variables on the local computer. Do not put them in a committed config file.

Windows CMD:
\`\`\`bat
set MATRIXFLOW_AGENT_A_KEY=PASTE_AGENT_A_KEY
set MATRIXFLOW_AGENT_B_KEY=PASTE_AGENT_B_KEY
\`\`\`

Use the two exact base URLs printed in the two GitHub job summaries. Add providers to your local \`opencode.jsonc\` (replace the example URLs):

\`\`\`jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "matrixflow-a": {
      "name": "MatrixFlow Agent A",
      "env": ["MATRIXFLOW_AGENT_A_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "https://AGENT-A-HOST.trycloudflare.com/v1"
      },
      "models": {
        "lfm2.5:8b": { "name": "LFM2.5 Agent A" }
      }
    },
    "matrixflow-b": {
      "name": "MatrixFlow Agent B",
      "env": ["MATRIXFLOW_AGENT_B_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "https://AGENT-B-HOST.trycloudflare.com/v1"
      },
      "models": {
        "lfm2.5:8b": { "name": "LFM2.5 Agent B" }
      }
    }
  }
}
\`\`\`

Select either \`matrixflow-a/lfm2.5:8b\` or \`matrixflow-b/lfm2.5:8b\` in OpenCode. Confirm the exact custom-provider field names against the installed OpenCode version if its config validator reports a schema difference.

The gateway returns structured tool calls to OpenCode. It does not execute them remotely. OpenCode must still enforce its normal local tool permissions and approval settings.

## Security and scope

- This is a development experiment, not a production service.
- The bearer key is generated independently inside each job and masked from normal Actions logs. The key is shown in that job's private Actions Summary so the owner can configure OpenCode.
- The public Cloudflare hostname alone is insufficient to call the model; a valid bearer key is required.
- The Quick Tunnel is temporary and does not require a Cloudflare account API token or named-tunnel configuration. It is not a permanent Cloudflare hostname.
- Do not submit secrets, private files or sensitive data. Use a fresh API key for every run and cancel the workflow when finished.
- GitHub-hosted runners are ephemeral and resource-limited. This design deliberately avoids rented servers and persistent hosts.
- Each runner has its own model copy; this is not yet distributed inference or shared memory. Cross-agent messaging and task delegation are the next test after both OpenCode providers work.
- The first gateway version emits OpenAI-compatible SSE response chunks after Ollama completes inference; it does not stream individual generated tokens yet.
