# MatrixFlow CPU token-speed benchmark

This benchmark uses upstream `llama-bench` against a fixed Qwen3 0.6B
Q4_K_M GGUF checkpoint on a GitHub-hosted CPU runner.

It reports two separate measurements:

- **Prompt processing (pp):** prompt tokens processed per second.
- **Text generation (tg):** generated tokens per second.

The workflow fixes the test shape at 512 prompt tokens, 128 generated tokens,
two repetitions, and two CPU threads. It records the runner CPU/RAM details,
the model SHA-256, and the raw JSON output as a 30-day workflow artifact.

## Important interpretation

This is a baseline for the model runtime on that particular hosted runner. It
is not a MatrixFlow speedup claim and it is not directly comparable to another
machine unless the CPU, thread count, model hash, llama.cpp revision, and
benchmark parameters are also recorded.

The benchmark excludes tokenizer and sampler overhead as documented by
llama.cpp. The separate MatrixFlow agent demo adds orchestration and tool-call
latency; that end-to-end measurement is a later benchmark stage.

## Reproduce locally

Build llama.cpp with its CPU backend and run:

```bash
llama-bench -m qwen3-0.6b-q4_k_m.gguf -p 512 -n 128 -r 2 -t 2 -o json
```

The workflow downloads the fixed model artifact and publishes the same raw
result plus hardware metadata.
