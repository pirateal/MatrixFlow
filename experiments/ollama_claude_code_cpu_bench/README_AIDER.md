# MatrixFlow Ollama + Aider CPU tournament

This experiment tests the same three Ollama models with Aider rather than Claude Code.
Aider has a documented Ollama integration using the `ollama_chat/` provider.
The run also probes Ollama's native structured tool-call output separately, so the
results distinguish model tool calling from Aider's code-editing protocol.

## Models
- `qwen2.5-coder:3b`
- `qwen3.5:4b`
- `qwen2.5-coder:7b`

## CPU-only controls
- GitHub-hosted `ubuntu-24.04` runner.
- `CUDA_VISIBLE_DEVICES` is empty; raw API requests set `num_gpu: 0`.
- One model loaded at a time; 16K context; no parallel inference.
- Captures `lscpu`, memory, GPU probe, Ollama version, Aider version, raw token speed, native tool-call probe, task latency, file checks, and pytest results.

## Tasks
1. Slugify function + tests.
2. CSV summary CLI + tests.
3. Repair average and stable-order unique functions without weakening tests.

Every task is independently checked with pytest and required-file checks.
The model's own statement that it completed a task is not treated as proof.

## Run
Use GitHub Actions workflow **MatrixFlow Ollama Aider CPU Model Tournament** on
branch `matrixflow-ollama-claude-code-cpu-bench-v1`.


The harness invokes Aider with `--message-file task_prompt.txt` from each task directory. This keeps the prompt path local to the isolated task workspace and prevents cross-task file access.
