# MatrixFlow Model Hub — GitHub Runner Demo

A temporary, browser-accessible model workstation hosted by one GitHub Actions runner.

## Workstation capabilities

- Live CPU, RAM, disk, network and runtime telemetry.
- Restricted command console and deterministic CPU/matrix/disk/network diagnostics.
- Curated local Ollama model catalogue with on-demand downloads and progress display.
- Streaming local model chat with first-token, token-count and throughput measurements.
- Safe MatrixFlow tool-call demonstration: runner telemetry and the deterministic 32x32 INT4-range matrix probe.
- External OpenAI-compatible and Ollama-compatible provider configuration and streaming chat.
- Opt-in two-way external tool bridge: an API model can request approved MatrixFlow diagnostics, receive the actual runner result, then continue its streamed response.
- Model IDs and connection tests fetched from configured external providers.

## Curated local model catalogue

The UI offers these allowlisted model tags (downloads happen only when requested):

| Model | Approximate Ollama download | Notes |
|---|---:|---|
| `qwen2.5:1.5b` | 0.99 GB | Small baseline |
| `qwen3:4b` | 2.5 GB | Tool-capable Qwen3 |
| `qwen3:8b-q4_K_M` | 5.2 GB | Larger Qwen3 baseline |
| `qwen3.5:2b` | 2.7–3.1 GB | Multimodal family |
| `qwen3.5:4b` | 3.3–4.0 GB | Multimodal family |
| `qwen3.5:9b-q4_K_M` | 6.6 GB | Larger multimodal model |
| `deepseek-r1:7b` | 4.7 GB | Reasoning-oriented |
| `llama3.1:8b` | 4.9 GB | Tool-capable |
| `granite4:tiny-h` | 4.2 GB | 7B-A1B hybrid Mamba-2, tool-calling tuned |
| `aga/OLMoE:7b` | 4.2 GB | MoE: 7B total, approximately 1B active |
| `qwen3:30b-a3b` | 19 GB | MoE; intentionally blocked on this 15.3 GiB runner |

Model sizes are catalogue estimates from the Ollama library and can vary by quantization or tag revision. The full model weights still need to fit in system RAM; a low active-expert count does not make the complete model file small. The 30B-A3B model is shown for reference but is blocked from installation on this runner.

Only one model pull and one inference request run at a time. The catalogue does not download every model at startup. Model downloads stay in the runner's job-local directory and disappear when the job ends.

## Tool calling

The local chat API can expose two restricted functions to models:

- `get_runner_status`: CPU, memory, disk and uptime only.
- `run_matrixflow_matrix_probe`: a deterministic 32x32 INT4-range reference matrix multiply.

The model can request these tools from either the local Ollama backend or an external API backend. For an external model, MatrixFlow sends the tool definitions in the provider request, validates the returned tool-call names and arguments, executes only the two fixed functions, sends the results back as tool messages, then makes one follow-up provider request and streams the final answer to the browser. Only one tool round is allowed per chat request, with at most two calls. No arbitrary shell, Python execution, network search, file access or secret access is offered to model tools. Tool access is opt-in in the chat UI.

## External API connectors

The **API Connections** view accepts two protocols:

- **OpenAI-compatible**: base URL normally ends in `/v1`; the server calls `/models` and `/chat/completions`.
- **Ollama-compatible**: base URL normally ends in `/api`; the server calls `/tags` and `/chat`.

Example bases:
- OpenAI: `https://api.openai.com/v1`
- Ollama Cloud: `https://ollama.com/api`

A model ID and optional bearer API key are configured in the UI. The key is stored only in the Python server's process memory for the lifetime of the runner job. It is not written to the repository, a local file, workflow logs or browser storage. Clearing the provider removes the in-memory value; ending the runner session removes it as well.

External providers must be reachable over HTTPS on port 443. Local/private IP destinations are rejected. This avoids allowing the public page to become a proxy into private network services. The runner sends prompts to whichever external provider is configured, so provider terms, data handling and usage charges still apply. External models only see MatrixFlow tool definitions when the user explicitly enables the safe tool bridge. The server does not forward arbitrary provider tool calls to a shell or plugin system.

## Session security

The workflow generates a random per-run bearer token. All `/api/*` routes require that token in an Authorization header. The token is delivered in a short-lived workflow artifact and passed to the browser in the URL fragment; browser JavaScript moves it into tab session storage and removes it from the address bar. The token is not included in ordinary HTTP requests as a URL query parameter.

This remains a temporary demonstration link. Anyone who receives the complete link can use the session until it expires. Do not share it publicly or enter credentials for accounts you do not control.

## Launch and lifetime

The workflow installs Ollama, downloads only the small baseline and Qwen3 8B models, runs smoke tests, starts the web service and exposes it through a Cloudflare Quick Tunnel. The remaining catalogue is on-demand.

GitHub-hosted runners are ephemeral. The runner, local models, in-memory provider credentials and session are removed at the end of the workflow job. This is not permanent hosting.

## Further engineering

For reproducible benchmarking, standardise the prompt, output cap, warm-up run, context length and repeat count; record the runner image, CPU, memory, Ollama version and model digest alongside every result. Treat OpenAI-compatible provider throughput as approximate wall-clock throughput unless the provider returns authoritative token and timing usage fields.


## External bridge integration tests

The test suite starts two local mock provider endpoints and runs the real workstation HTTP handler against them. It verifies:

- Session-token enforcement and that the configured API key is not returned by the status endpoint.
- OpenAI-compatible SSE tool-call parsing and tool-result follow-up messages, including fragmented tool-call deltas.
- Ollama-compatible NDJSON tool-call parsing and tool-result follow-up messages.
- OpenAI unsupported-parameter fallbacks, opt-in tool access and external redirect blocking.
- The provider receives only the two advertised MatrixFlow tools.
- Arbitrary tool names and non-empty tool arguments are rejected.
- Switching providers clears the conversation context so previous prompts are not silently sent to a different provider.

Run the tests from the repository root:



```bash
python3 -m py_compile experiments/ai-workstation/server.py
python3 -m unittest discover -s experiments/ai-workstation/tests -p 'test_*.py' -v
```

The tests use deterministic local mocks. They validate the two-way protocol and streaming adapter but do not replace a live authenticated inference test against a real provider account.
