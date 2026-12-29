# MatrixFlow external CPU language-model API — verified milestone

**Date:** 29 December 2026  
**Status:** Verified live by the project owner  
**Branch:** `matrixflow-two-runner-opencode-cloudflare-v1`  
**Workflow:** [MatrixFlow Single Runner Ollama API, run #52506048803](https://github.com/pirateal/MatrixFlow/actions/runs/52506048803)  
**Commit:** `b16bc428106507dff8c5b532eb3c930ab0e002fa`

## Achievement

MatrixFlow successfully launched a language model on one ephemeral GitHub-hosted Ubuntu CPU runner, exposed it through a Cloudflare Quick Tunnel, and made it reachable externally through an OpenAI-compatible HTTP API. The project owner independently confirmed that the external API was working.

This is a real remote inference endpoint, not a local mock or a model running on the user's workstation.

### Verified configuration

- Runtime: Ollama.
- Model: `gemma4:12b-it-q4_K_M`.
- Execution: CPU-only GitHub-hosted Ubuntu 24.04 runner.
- Runner target: standard 4-logical-CPU / approximately 16-GiB RAM class.
- Model concurrency: one model, one parallel request.
- API gateway: `runner-chat/server.py`.
- Public ingress: free Cloudflare Quick Tunnel.
- Public endpoint at the time of the successful run: `https://inherited-beings-tones-reef.trycloudflare.com`.
- OpenAI-compatible base URL at that time: `https://inherited-beings-tones-reef.trycloudflare.com/v1`.

### Verified endpoints

| Purpose | Path |
|---|---|
| Health | `/health` |
| Model list | `/v1/models` |
| OpenAI-compatible chat | `/v1/chat/completions` |
| Browser chat | `/` |
| WebSocket stream | `/ws` |

### GitHub Actions evidence

Run #52506048803 completed these steps successfully:

1. Hardware inventory and model selection.
2. Ollama installation and service startup.
3. Model pull and warm-up.
4. Baseline inference and native tool-call smoke test.
5. OpenAI-compatible gateway startup.
6. Cloudflare Quick Tunnel registration and URL publication.
7. Live API address artifact publication.
8. Local gateway health and model-list verification.

The workflow then entered its keep-alive step. The project owner confirmed the external endpoint worked from outside the runner.

### Earlier failure and repair

The first single-runner attempt, run #52505146837, was cancelled after the public hostname was captured but a premature DNS check failed. The issue was in the workflow's readiness test: tunnel registration and public DNS propagation were treated as the same condition. The retry separated local gateway health from tunnel registration, publishes the URL as an artifact, and no longer requires immediate public DNS resolution to pass the tunnel setup step.

The earlier two-runner LFM2.5 trial failed before starting Cloudflare ingress because the model did not emit a native structured tool call in that test prompt. That was a model/tool-call reliability failure, not proof that the external networking design was broken.

## What this proves — and what it does not

**Proven:**
- A hosted CPU runner can load and serve a language model using Ollama.
- MatrixFlow's gateway can expose the model through OpenAI-compatible HTTP routes.
- Cloudflare Quick Tunnel can provide external HTTPS ingress without a paid server or a Cloudflare account token.
- An external client can reach the live model API; the owner confirmed it.
- A native tool-call smoke test passed in the successful workflow.

**Not yet proven:**
- Persistent or fixed API addressing. Quick Tunnel hostnames are temporary and change between runs.
- Authentication or production-grade protection. The current Quick Tunnel API is public and unauthenticated.
- Two independent model runners working together through this API.
- Reliable multi-step tool calling across many prompts and repeated trials.
- Production uptime, latency under concurrent load, or durable model state after the runner stops.

The workflow's GitHub-hosted runner is ephemeral. Cancelling the workflow or reaching its time limit terminates the model and the temporary public API.

## Next phase: controlled 10-model CPU / tool-calling sweep

The next experiment is a sequential, single-model-at-a-time comparison on the same target class:

- 4 CPU threads.
- 16 GiB RAM.
- CPU-only.
- Ollama.
- 4,096-token context for comparable initial tests.
- One model resident at a time; unload and remove it before loading the next candidate.

Measure model download and load time, peak resident memory, prompt processing tokens/second, generation tokens/second, first-token latency, total request time, tool-call pass rate, correct tool name, valid JSON arguments, and end-to-end tool result handling.

Run repeated tool-call trials, not a single yes/no sample. A model is only classed as tool-capable after it selects the correct function, supplies schema-valid arguments, accepts the tool result, and produces the expected follow-up response. Keep raw JSON and logs as artifacts.

See [CPU_MODEL_SWEEP_10_CANDIDATES.md](CPU_MODEL_SWEEP_10_CANDIDATES.md) for the researched candidate list and test order.

## Safety

The Quick Tunnel endpoint is unauthenticated and temporary. Anyone who knows the URL can send inference requests and consume runner CPU. Do not send credentials, personal data, private source code, or other secrets. Stop the workflow to shut down the endpoint.
