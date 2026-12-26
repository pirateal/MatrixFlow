# MatrixFlow AI Workstation — Ollama Chat Demo

A temporary browser-accessible Linux workstation hosted by a single GitHub Actions runner.

## Features

- Live CPU, memory, disk, process, network and runtime telemetry.
- Restricted terminal-style console with an explicit command allowlist.
- Bounded CPU, disk, network and 32×32 INT4-range matrix reference tests.
- Arithmetic-only expression calculator (no Python statement execution).
- Read-only preview of selected project files.
- Streaming chat with a local Ollama model.
- First-token latency, generated token count, prompt token count, total response time and generated tokens/second.

## Language model

The session workflow installs Ollama on the ephemeral runner and downloads:

- Model: `qwen2.5:1.5b`
- Quantization: Ollama library's `Q4_K_M` variant
- Published download size: approximately 986 MB
- Context configured by this demo: 2,048 tokens
- Maximum output configured by this demo: 160 tokens per response

The browser calls the workstation's Python API. The Python service talks to Ollama on `127.0.0.1:11434`; Ollama's port is not exposed through the public tunnel.

## Benchmark interpretation

The UI calculates generation throughput from Ollama's returned `eval_count / eval_duration`. Time to first token is measured by the browser from the start of the request until the first non-empty streamed text fragment arrives.

Repeat the standard test several times. The first request may include model loading; subsequent requests normally use the loaded model. CPU allocation, shared-host contention, prompt length, output length, context size and thermal/runtime behaviour can all affect the result. These are measurements of this GitHub-hosted runner and this specific quantized model—not a comparison with local GPU inference.

## Public-interface safety limits

- No arbitrary shell or Python execution.
- One model is pinned server-side; the browser cannot select another model.
- One model request at a time.
- Per-client cooldown between chat requests.
- Message history limited to eight messages; each message is limited to 1,800 characters.
- Context and generated output are capped.
- No model tools, file upload, secret access or server-side file editing.
- Workspace file previews are read-only and allowlisted.

The public tunnel is temporary and should be used only as a demonstration. Do not add unrestricted shell execution or expose Ollama's raw API publicly. A persistent interactive workstation needs authenticated access, isolation, resource quotas and managed storage.

## Launch

The `MatrixFlow AI Workstation — Ollama Chat` workflow starts from a push to this branch or a manual dispatch. The run summary contains the temporary Cloudflare URL. A small workflow artifact also stores the URL while the runner remains online.

The job is ephemeral. When it ends, its model files, process state and local workspace disappear unless separately saved to an external persistent store.
