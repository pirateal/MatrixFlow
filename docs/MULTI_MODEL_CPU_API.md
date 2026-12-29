# MatrixFlow multi-model CPU API

This service exposes models qualified by the 2026-12-29 four-thread / 16-GiB CPU sweep (GitHub Actions run [#52509294338](https://github.com/pirateal/MatrixFlow/actions/runs/52509294338)).

## Runtime policy

- Four CPU threads, 4096-token context, CPU-only.
- All selectable model weights are downloaded and retained on runner disk. The prior qualification runner reported a 145-GB root filesystem with 85 GB free before model downloads; the deployment workflow requires at least 55 GB free before provisioning.
- Exactly one model is loaded in RAM at a time.
- Model switching is serialized with inference. A switch waits for the current request, unloads the old model, warms the selected model, and then makes it active.
- A failed switch attempts to restore the previously active model.
- OLLAMA_MAX_LOADED_MODELS=1 and OLLAMA_NUM_PARALLEL=1 reinforce the one-model policy.

## Model catalogue

Nine models are selectable. Qwen3 4B is retained in the registry as a failed candidate but is not selectable because it passed 0/15 structured tool-call trials.

| Model | Tool calls | Tool-result round trips | Generation tok/s | Qualification |
|---|---:|---:|---:|---|
| LiquidAI/lfm2.5-1.2b-instruct | 15/15 | 15/15 | 27.83 | Fully validated; default |
| lfm2.5:8b | 15/15 | 15/15 | 18.40 | Fully validated; MoE |
| granite4:tiny-h | 15/15 | 10/15 | 19.61 | Partial round-trip |
| qwen3.5:0.8b | 11/15 | 2/15 | 10.28 | Experimental |
| qwen3.5:2b | 15/15 | 4/15 | 13.26 | Partial round-trip |
| qwen3.5:4b | 15/15 | 0/15 | 6.93 | Tool-call selection only |
| qwen3.5:9b | 15/15 | 3/15 | 3.71 | Partial round-trip |
| gemma4:e4b-it-q4_K_M | 15/15 | 0/15 | 7.23 | Tool-call selection only |
| gemma4:12b-it-q4_K_M | 15/15 | 6/15 | 4.20 | Partial round-trip |

These are 15 deterministic mock-tool trials per model (3 repeats x 5 cases), not a guarantee of arbitrary tool-use accuracy.

## API

- GET /health — active and loaded model.
- GET /v1/models — selectable OpenAI-compatible model list with benchmark metadata.
- GET /admin/model — current model (requires admin bearer token).
- POST /admin/model — select and load a model directly (requires admin bearer token).
- POST /v1/chat/completions — OpenAI-compatible inference with no API key or bearer token required. Set `model` to any selectable model ID; if it differs from the active model, the gateway serially switches models before inference.
- The public OpenAI chat route is limited to six requests per minute per client IP and returns HTTP 429 with `Retry-After` when exceeded.
- Existing /ws and browser /api/chat routes use the active model and remain bearer-token protected.

### Select model

    curl -X POST "$BASE_URL/admin/model" \
      -H "Authorization: Bearer $MATRIXFLOW_ADMIN_TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"model":"lfm2.5:8b"}'

### OpenAI-compatible chat

    curl "$BASE_URL/v1/chat/completions" \
      -H "Authorization: Bearer $MATRIXFLOW_ADMIN_TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"model":"lfm2.5:8b","messages":[{"role":"user","content":"Explain MatrixFlow briefly."}]}'

OpenAI-compatible `/v1/chat/completions` does not require an API key. Configure OpenCode with an empty API key, or a harmless placeholder if its provider form requires a value. The admin-only `/admin/model`, `/ws`, and browser `/api/chat` routes remain bearer-token protected.

## Deploy on GitHub Actions

Run .github/workflows/matrixflow-multi-model-api.yml manually. The workflow provisions all nine selectable models to runner disk, starts the API on LFM2.5 1.2B, verifies switching to the LFM2.5 8B-A1B MoE model, runs an OpenAI-compatible inference request, and restores the default model. It then exposes the service through a temporary Cloudflare Quick Tunnel.

The runner and public URL exist only while the workflow remains running; canceling the workflow stops the API. The Quick Tunnel is temporary and public: anyone who obtains the URL can submit prompts, consume runner capacity, and change the active model. The per-IP request limit is only a basic guard. Use test data only and do not expose private prompts or sensitive information. For durable external access, use Cloudflare Access or another authentication layer on a persistent host.
