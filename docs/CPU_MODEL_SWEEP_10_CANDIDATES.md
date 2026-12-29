# MatrixFlow CPU model sweep — ten candidates for 4 threads / 16 GiB RAM

**Target:** Ubuntu 24.04, CPU-only, four Ollama threads, 16 GiB RAM, one model loaded at a time.  
**Initial context:** 4,096 tokens to keep the first comparison consistent and control KV-cache memory.  
**Purpose:** identify the best practical local agent model by tool-call reliability, end-to-end tool use, token throughput and memory footprint—not by parameter count alone.

## Automated test workflow

- Workflow: [MatrixFlow 10-Model CPU Agent Sweep](../.github/workflows/matrixflow-cpu-10-model-sweep.yml)
- Current execution: [GitHub Actions run #52509294338](https://github.com/pirateal/MatrixFlow/actions/runs/52509294338)
- Harness: `runner-chat/model_sweep.py`
- Outputs: `model-sweep.json`, `model-sweep.md`, and the full runner inventory in the `matrixflow-10-model-cpu-sweep` artifact.

## Selection principles

1. Prefer models with documented function/tool calling or agent use.
2. Include multiple MoE or hybrid architectures, but do not confuse active parameters with total resident model memory.
3. Keep quantized model files comfortably below the 16-GiB machine limit so Linux, Ollama, runtime buffers and KV cache also fit.
4. Test one model at a time. Unload and remove it before the next candidate.
5. Use the exact same prompt set, tool schema, context length, thread count and repetition count for all models.
6. Keep the previously successful MatrixFlow models in the comparison as baselines.

## Ten selected candidates

Approximate Ollama download sizes are package/model file sizes, not total runtime RAM. Actual memory use must be measured on the runner.

| # | Ollama model tag | Approx. model size | Architecture / role | Why it is in the sweep |
|---:|---|---:|---|---|
| 1 | `LiquidAI/lfm2.5-1.2b-instruct` | ~0.85 GB | Small LFM instruct model | Previously passed the seven-tool-call BBS collaboration test; prior measured mean 29.27 generated tok/s on x64 4-logical-CPU runner. Fast/lightweight agent baseline. |
| 2 | `lfm2.5:8b` | 5.2 GB | LFM2.5-8B-A1B MoE; 8.47B total, ~1B active | Previously passed the full BBS agent exchange on x64 and ARM64. Prior successful ARM64 mean 33.87 tok/s; strongest known MoE agent candidate in this RAM class. |
| 3 | `granite4:tiny-h` | 4.2 GB | Granite Hybrid Mamba; 6.94B total, 7B-A1B-H family | Previously passed the same seven-call BBS acceptance test at 20.75 tok/s. A distinct hybrid architecture with documented function-calling support. |
| 4 | `qwen3.5:0.8b` | 1.2–1.3 GB | Small Qwen3.5 model | Lowest-memory Qwen3.5 baseline; useful for routing, classification and simple tools. |
| 5 | `qwen3.5:2b` | 2.7–3.1 GB | Small Qwen3.5 model | Tests whether a small increase in model capacity materially improves tool selection and argument quality. |
| 6 | `qwen3.5:4b` | 3.3–4.0 GB | Qwen3.5 compact model | Likely balance point between speed, capability and RAM; Qwen3.5 family supports tools and uses a hybrid/sparse-MoE architecture. |
| 7 | `qwen3.5:9b` | 6.6–7.6 GB | Qwen3.5 larger sparse/hybrid model | Larger Qwen agent candidate while remaining within the 16-GiB target at modest context. Compare capability gain against the speed penalty. |
| 8 | `qwen3:4b` | 2.5 GB | Dense Qwen3 Q4_K_M | Earlier generation, smaller and well-established tool-capable baseline; useful to compare against Qwen3.5. |
| 9 | `gemma4:e4b-it-q4_K_M` | 6.6 GB | Gemma 4 E4B instruction-tuned Q4_K_M | Smaller Gemma agent model; native function-calling support and agentic workflow positioning. |
| 10 | `gemma4:12b-it-q4_K_M` | ~7.7–8.0 GB | Gemma 4 12B Q4_K_M | Current externally verified MatrixFlow API model. Keep it as the reference baseline for external API behaviour and compare with smaller alternatives. |

### Mixture-of-Experts and hybrid focus

The priority MoE candidate is LFM2.5-8B-A1B: its total parameter count is 8.47B but it activates approximately 1B parameters per token. Qwen3.5 adds a second sparse/hybrid family candidate. Granite4 Tiny-H is a hybrid Mamba architecture, not a conventional sparse MoE; it is included because it already passed MatrixFlow's real tool-execution test.

Do not select models only by active parameter count. CPU inference still needs model weights and working memory accessible; a 25B or 30B MoE with 3–4B active parameters may still exceed a 16-GiB host's RAM if the quantized weights are too large.

## Explicit exclusions for this 16-GiB profile

- `gemma4:26b`: Gemma describes this as a 25.2B total / 3.8B active MoE, but published Ollama packages are approximately 16–19 GB. That is already at or above the entire machine RAM before the OS, runtime and KV cache. Do not put it in the normal sweep.
- `qwen3:30b-a3b`: 30B-A3B is an interesting MoE, but the standard Q4_K_M Ollama package is approximately 19 GB. It is not a safe 16-GiB candidate.
- `lfm2.5:24b`: 24B total / ~2B active is attractive architecturally, but the Q4_K_M package is around 15 GB. It leaves too little memory for a stable 16-GiB CPU service and is excluded from the standard run.

These are future larger-runner or deliberately low-bit quantization experiments, not valid comparisons against the ten normal candidates.

## Standardized test protocol

Each model must complete these stages with the same 4-thread / 4K-context settings:

1. **Download and load:** record download duration, load/warm-up duration, model file size and Ollama-reported loaded size.
2. **Normal generation:** run fixed short, medium and longer prompts. Record prompt tokens, prompt-evaluation time/rate, generated tokens, generation time/rate, first-token latency and total wall time.
3. **Tool selection:** run at least 10 varied function-call prompts against a fixed tool schema. Include calculator, runner status, file listing, read-only repository lookup, and task-queue status. The model must return a structured function call—not merely describe the call in prose.
4. **Argument validation:** validate exact function name, JSON parse, required keys, types and allowed values. Score each attempt separately.
5. **Tool-result round trip:** execute only safe deterministic mock tools in the benchmark harness, append the tool result to the conversation, and verify the model produces the expected follow-up. Do not give the model arbitrary shell or host access during model scoring.
6. **Repeatability:** repeat the tool-call suite at least three times with fresh conversations. Report pass rate and variance; one successful call is not enough.
7. **Memory and stability:** sample peak RSS / cgroup memory, Ollama loaded model size, CPU utilization and errors. Test for OOM, swapping and stalled generation.
8. **API compatibility:** for the best candidates, run the same OpenAI-compatible `/v1/chat/completions` request through the MatrixFlow gateway and test tool-call serialization and tool-result handoff.

### Required result fields

- Model tag, model digest, quantization and downloaded bytes.
- Runner CPU model, architecture, logical/physical cores, RAM available and cache topology.
- Ollama version, threads, context and runtime options.
- Model load time, peak RSS, prompt tokens/s, generation tokens/s, time-to-first-token and total request time.
- Tool attempts, valid structured calls, correct function selection, valid arguments, successful tool round trips and repeatability.
- Failure reason (invalid JSON, wrong function, missing arguments, plain text instead of tool call, timeout, OOM, etc.).

### Ranking

Rank by:
1. Tool-call pass rate and correct tool-result round trips.
2. Reliability across repeated runs.
3. End-to-end task time, not token speed alone.
4. Generation and prompt throughput.
5. Memory headroom and stability.

A fast model that frequently fails to call the right tool is not the best MatrixFlow agent.

## Sources

- [LFM2.5 Ollama model family](https://ollama.com/library/lfm2.5) — LFM2.5-8B-A1B tool/agent positioning and model tags.
- [LFM2.5 8B details](https://ollama.com/library/lfm2.5:8b) — 8.47B total, Q4_K_M, approximately 5.2 GB.
- [Granite 4 Tiny-H](https://ollama.com/library/granite4:tiny-h) — 6.94B hybrid model, Q4_K_M, approximately 4.2 GB, function-calling capability.
- [Qwen3.5 model family](https://ollama.com/library/qwen3.5) — tool support and 0.8B / 2B / 4B / 9B / larger tags.
- [Qwen3.5 tags](https://ollama.com/library/qwen3.5/tags) — download size ranges for 0.8B, 2B, 4B and 9B.
- [Qwen3 4B](https://ollama.com/library/qwen3:4b) — Q4_K_M approximately 2.5 GB; tools supported.
- [Gemma 4 model family](https://ollama.com/library/gemma4) — agentic and native function-calling capabilities, E2B/E4B/12B/26B variants, MoE details.
- [Gemma 4 E4B Q4_K_M](https://ollama.com/library/gemma4:e4b-it-q4_K_M) — approximately 6.6 GB.
- [Ollama tool calling documentation](https://docs.ollama.com/capabilities/tool-calling).
- Prior MatrixFlow experiment record: [OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md](matrix_bbs/OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md), branch `matrix-bbs-ollama-model-sweep-v1`. This records the earlier seven-call agent validation and measured results.
