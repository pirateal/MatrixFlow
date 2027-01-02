# MatrixFlow CPU agent-harness tournament

Compare Aider, OpenCode and Claude Code against four Ollama models on one identical
small Python coding task. Each model is loaded one at a time on GitHub Ubuntu 24.04.
No CUDA/GPU is used.

Models: qwen2.5-coder:3b, qwen3.5:4b, qwen2.5-coder:7b, qwen3:4b.
Agent programs: Aider (ollama_chat provider), OpenCode (native Ollama provider),
and Claude Code (Ollama Anthropic-compatible endpoint with model aliases pinned).

Evidence includes runner hardware, version inventory, raw inference token rates, native
structured tool-call probe, per-agent logs, file checks, pytest output, elapsed time,
and timeouts. A combination passes only when both required files exist and pytest
succeeds. The model's final text or process exit status is not sufficient.

All work is isolated to matrixflow-agent-harness-tournament-v1; main is untouched.
