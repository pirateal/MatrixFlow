# MatrixFlow 16GB CPU Model Lab

A separate model-selection workflow that preserves the existing MatrixFlow Ollama gateway and Cloudflare Quick Tunnel API while comparing candidate models on a CPU-only Linux runner.

Workflow: [MatrixFlow AI Model Lab (16GB CPU)](../.github/workflows/matrixflow-ollama-model-lab.yml)

## Target profile

- 16 GiB RAM class runner
- Four Ollama CPU threads
- 4,096-token context
- One model loaded at a time; each candidate is unloaded and removed before the next
- No GPU required or used

## Candidates

| Model | Role |
|---|---|
| qwen3.5:4b | Small baseline |
| qwen3:8b | Larger Qwen comparison |
| qwen3.5:9b | Larger Qwen candidate with sparse MoE components in its published architecture |
| gemma4:12b-it-q4_K_M | 11.9B Q4_K_M, approximately 8 GB on disk |

Gemma 4 26B is an MoE model with about 4B active parameters, but its quantised model files are roughly 16–19 GB. That is not a practical first test on a 16 GiB machine, so it is excluded to avoid disk exhaustion or severe swapping. Qwen3.5 9B provides an MoE-architecture candidate within the target memory class.

## Benchmark method

Each model is downloaded, warmed up, and tested with the same settings:

1. Arithmetic exact-answer smoke test.
2. Simple deductive-logic smoke test.
3. Short CPU/cache engineering explanation.
4. OpenAI-style function/tool-call emission test.

The report records responses, correctness flags, generation tokens/second, wall time, and tool-call output. The selector prefers the most passed smoke tests, then tool-call success, then measured speed. This is a compact engineering screen, not a comprehensive intelligence or coding benchmark.

Results are written to runner-inventory/model-benchmark.json and model-benchmark.md, then uploaded as the matrixflow-16gb-cpu-model-report artifact (30-day retention).

## Launch and API

1. Open the repository Actions tab.
2. Choose MatrixFlow AI Model Lab (16GB CPU).
3. Run the workflow with ubuntu-24.04 or another compatible Linux runner label.
4. After benchmarking, the run summary prints the selected model and temporary Cloudflare hostname.
5. Use the same endpoints as the original gateway:

| Service | Path |
|---|---|
| Browser chat | / |
| Health | /health |
| OpenAI-compatible model list | /v1/models |
| OpenAI-compatible chat | /v1/chat/completions |
| WebSocket stream | /ws |

The hostname is generated for each run and shown in the workflow summary. The API gateway is the existing runner-chat/server.py, so existing clients keep the same API paths. The selected model is served for that run.

## Security and lifecycle

The Cloudflare Quick Tunnel is temporary and unauthenticated. Anyone with the URL can send requests and consume CPU. Do not send secrets, private prompts, or confidential data. Cancel the workflow to stop the API, tunnel, and runner.
