# MatrixFlow External API Bridge — Engineering Notes

**Branch:** matrixflow-external-tool-bridge-v1  
**Purpose:** Connect MatrixFlow Workstation to an OpenAI-compatible or Ollama-compatible model endpoint and permit tightly bounded, opt-in tool round trips.

## Data path

The external tool bridge implements the following exchange:

1. The browser sends the conversation to the authenticated MatrixFlow workstation API.
2. The workstation sends the prompt and (only when enabled) two MatrixFlow tool definitions to the selected external provider.
3. The provider streams a tool-call response.
4. MatrixFlow parses the provider stream, validates the tool name and argument object, and executes only an approved local function.
5. MatrixFlow sends the actual tool result back to the same provider as a tool message.
6. MatrixFlow makes one follow-up request without tool definitions and streams the model's final answer back to the browser.

This means the network path is genuinely bidirectional: provider request → provider tool call → local MatrixFlow execution → tool result sent upstream → model response returned downstream.

## Supported protocols

| Protocol | Model-list check | Streaming chat |
|---|---|---|
| OpenAI-compatible | GET /v1/models | POST /v1/chat/completions, SSE |
| Ollama-compatible | GET /api/tags | POST /api/chat, NDJSON |

The API base URL must use HTTPS on port 443 and the expected suffix (/v1 or /api). Local and private destinations are rejected. External redirects are blocked so bearer credentials are not forwarded to an unapproved redirect target. Provider credentials are retained in process memory only; the status route returns only whether a key is set. Switching the chat backend clears the conversation context so prior prompts are not silently sent to a different provider.

## MatrixFlow tool allowlist

Only these two calls are exposed:

- **get_runner_status** — CPU, memory, disk and uptime values. It does not return credentials or environment variables.
- **run_matrixflow_matrix_probe** — deterministic 32×32 INT4-range reference matrix multiply with shape, MAC count, elapsed time and checksum.

The bridge permits one tool round per chat request and at most two tool calls in that round. Tool arguments must be an empty JSON object. Unknown tool names, non-object arguments and non-empty arguments are rejected and returned as tool errors. There is no arbitrary shell, Python, filesystem, network-search or plugin dispatch from a model response.

Tool calling is opt-in in the browser. It can be used with either a local Ollama model or the external provider selected in the chat backend selector.

## Streaming and metrics

- OpenAI-compatible SSE delta.content is forwarded to the browser as MatrixFlow NDJSON message events.
- OpenAI-compatible streamed tool_calls fragments are reassembled before validation.
- A narrow OpenAI compatibility retry removes optional parameters only after an upstream 400/422 explicitly identifies one as unsupported; authentication and model errors are not retried.
- Ollama NDJSON message content and complete tool-call records are normalised into the same browser event stream.
- Ollama usage timing is retained when supplied.
- OpenAI-compatible token usage is retained when supplied; otherwise generation throughput is labelled approximate server wall time.
- The final browser event includes done, token counts when available, and timing metadata.

## Network diagnostics and runner packages

The workstation's matrixflow network diagnostic now checks:

- DNS resolution, TCP/443 and a TLS handshake for GitHub, Cloudflare, api.openai.com and ollama.com.
- OpenAI's unauthenticated /v1/models endpoint. HTTP 401 is the expected result without a key.
- Ollama's public /api/tags catalogue. HTTP 200 and the number of returned model entries are reported when available.

The Model Hub launch workflow installs these Linux utilities for network investigation:

- **jq** — inspect provider JSON responses.
- **dnsutils** — dig DNS queries.
- **netcat-openbsd** — TCP port reachability checks.

The Python service and deterministic integration tests use the Python standard library; no third-party Python dependency is required for this bridge.

## Verification record

Latest GitHub Actions verification: https://github.com/pirateal/MatrixFlow/actions/runs/51917396924

Verified in that run:

- Python syntax check — PASS.
- Live OpenAI /v1/models probe — PASS, HTTP 401 without credentials as expected.
- Live Ollama /api/tags probe — PASS, 30 public catalogue entries returned.
- OpenAI-compatible SSE tool round trip against a deterministic local mock provider — PASS, including fragmented tool-call deltas.
- Ollama-compatible NDJSON tool round trip against a deterministic local mock provider — PASS.
- OpenAI-compatible unsupported-parameter fallback — PASS.
- External tools remain opt-in — PASS.
- External redirects are blocked — PASS.
- Session-token enforcement and API-key non-disclosure check — PASS.
- Tool allowlist and invalid argument checks — PASS.
- Browser JavaScript syntax check — PASS.

The current deterministic suite runs five integration tests, including opt-in behavior, redirect blocking, full local tool execution, split SSE tool-call fragments and unsupported-field retries. The mock-provider suite tests the full MatrixFlow request/response adapter and local tool execution without a private key. The live endpoint probes test connectivity and authentication boundaries only. **A successful authenticated generation using a real user-supplied API key has not yet been verified.** To do that, enter the key in the workstation's API Connections panel and run a small test prompt; do not put keys in chat, source files or workflow logs.

## Relevant files

- **experiments/ai-workstation/server.py** — provider transport, stream parsing, tool validation and execution.
- **experiments/ai-workstation/index.html** — backend selector, opt-in tool bridge and streamed result display.
- **experiments/ai-workstation/tests/test_external_tool_bridge.py** — local mock-provider integration tests.
- **.github/workflows/external-tool-bridge-ci.yml** — live endpoint preflight and deterministic CI checks.
- **.github/workflows/matrixflow-model-hub-session.yml** — runner package installation and live session startup.

## Next validation

Once a provider key is configured in the browser, use the Test connection / list models action, then select **External API provider** in AI Chat and enable the safe tool bridge. Run the MatrixFlow tool test once and confirm the provider's final answer includes the returned matrix checksum and runner telemetry. This last stage exercises the real provider's tool-calling implementation and may incur a small provider usage charge.
