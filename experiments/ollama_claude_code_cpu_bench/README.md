# Ollama + Claude Code CPU Model Tournament

This experiment tests local Ollama models **through Claude Code**, not just raw chat. It uses one GitHub-hosted Ubuntu 24.04 runner and runs models sequentially to avoid cross-model CPU/RAM contention.

## Models

- `qwen2.5-coder:3b`
- `qwen3.5:4b`
- `qwen2.5-coder:7b`

The workflow uses Ollama's Anthropic-compatible local API:
`ANTHROPIC_BASE_URL=http://127.0.0.1:11434`, `ANTHROPIC_AUTH_TOKEN=ollama`, and `ANTHROPIC_API_KEY=`.

## Workload per model

1. Raw inference probe: prompt/completion token counts, load time, prompt evaluation speed, generation tokens/sec.
2. Slugify implementation with tests.
3. CSV-to-JSON summary CLI with tests.
4. Bug-fix task with existing failing tests and added edge-case tests.

Claude Code is run non-interactively with a bounded turn count and timeout. Every task gets a fresh directory. The harness independently checks required files and executes pytest after Claude Code exits.

## CPU-only controls

- GitHub-hosted `ubuntu-24.04`, no GPU runner.
- `CUDA_VISIBLE_DEVICES=`.
- Ollama `num_gpu=0` on the raw inference request.
- One model loaded at a time; each model is stopped and removed before the next.
- Hardware inventory, Ollama/Claude versions, raw speed metrics, CLI output, test logs and generated project files are uploaded even on failure.

## Interpretation

A model only counts as a task success if the required deliverables exist **and** the independent test command passes. Raw tokens/sec is not a coding score. Compare it alongside task pass count and elapsed time. A model may be fast but fail tool use or code correctness.

## Launch

Push to `matrixflow-ollama-claude-code-cpu-bench-v1` or manually dispatch the workflow:

https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-ollama-claude-code-cpu-bench.yml

No changes are made to `main`. This workflow only reads repository contents and uploads run artifacts.
