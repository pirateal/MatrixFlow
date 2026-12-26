# MatrixFlow AI Workstation — Ollama Chat Demo

A temporary browser-accessible Linux workstation hosted by a single GitHub Actions runner.

## Features

- Live CPU, memory, disk, process, network and runtime telemetry.
- Restricted terminal-style console with an explicit command allowlist.
- Bounded CPU, disk, network and 32×32 INT4-range matrix reference tests.
- Arithmetic-only expression calculator (no Python statement execution).
- Read-only preview of selected project files.
- Streaming chat with two local Ollama models: Qwen2.5 1.5B (default) and Qwen3 8B Q4_K_M.
- First-token latency, generated token count, prompt token count, total response time and generated tokens/second.
- Browser speech-to-text through Web Speech recognition where supported.
- Browser text-to-speech with optional automatic spoken replies, replay and stop controls.

## Language model

The session workflow installs Ollama on the ephemeral runner and downloads two models:

- Default model: `qwen2.5:1.5b` — approximately 986 MB.
- Comparison model: `qwen3:8b-q4_K_M` — approximately 5.2 GB.
- Both run through the local Ollama API, one model request at a time.
- Context configured by this demo: 2,048 tokens
- Maximum output configured by this demo: 160 tokens per response

The browser calls the workstation's Python API. The Python service talks to Ollama on `127.0.0.1:11434`; Ollama's port is not exposed through the public tunnel. For Qwen3, the server sends the top-level `think: false` request flag so generation budget goes to the visible answer field rather than a separate thinking field.

## Benchmark interpretation

The UI calculates generation throughput from Ollama's returned `eval_count / eval_duration`. Time to first token is measured by the browser from the start of the request until the first non-empty streamed text fragment arrives.

Repeat the standard test several times. The first request may include model loading; subsequent requests normally use the loaded model. CPU allocation, shared-host contention, prompt length, output length, context size and thermal/runtime behaviour can all affect the result. These are measurements of this GitHub-hosted runner and this specific quantized model—not a comparison with local GPU inference.

## Public-interface safety limits

- No arbitrary shell or Python execution.
- The browser can select only the two models preloaded by the launch workflow.
- One model request at a time.
- Per-client cooldown between chat requests.
- Message history limited to eight messages; each message is limited to 1,800 characters.
- Context and generated output are capped.
- No model tools, external API proxy, file upload, secret access or server-side file editing.
- Workspace file previews are read-only and allowlisted.

The public tunnel is temporary and should be used only as a demonstration. Do not add unrestricted shell execution or expose Ollama's raw API publicly. A persistent interactive workstation needs authenticated access, isolation, resource quotas and managed storage.

## Launch

The `MatrixFlow AI Workstation — Ollama Chat` workflow starts from a push to this branch or a manual dispatch. The run summary contains the temporary Cloudflare URL. A small workflow artifact also stores the URL while the runner remains online.

The job is ephemeral. When it ends, its model files, process state and local workspace disappear unless separately saved to an external persistent store.


## Voice input and output

The chat page uses browser-native capabilities rather than another server-side model:

- **Speech-to-text:** the microphone control uses `SpeechRecognition` or `webkitSpeechRecognition` when available. The recognised transcript is placed into the chat box for review; the user presses Send to submit it.
- **Text-to-speech:** `speechSynthesis` speaks completed assistant replies. Automatic speaking can be switched off; the last response can be replayed or stopped.
- The default recognition language is Australian English (`en-AU`). Voice availability depends on the browser, operating system, microphone permission and browser speech service. HTTPS is used by the temporary Cloudflare tunnel.
- If speech recognition is unavailable or permission is denied, ordinary typed chat continues to work. Voice audio is handled by the browser and is not uploaded to the MatrixFlow Python workstation API.

## Visible-reply regression check

Before exposing a new session, the workflow sends a short prompt to both preloaded models and requires a non-empty final `message.content` response as well as non-zero generated-token statistics. This catches the silent-response condition where a thinking-capable model consumes output tokens without filling the UI's visible answer field.
