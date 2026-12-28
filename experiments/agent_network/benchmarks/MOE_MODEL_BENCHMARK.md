# Q4 MoE model benchmark

## Selected model

The first larger sparse-model CPU target is
`tensorblock/DeepSeek-V2-Lite-Chat-GGUF`, file
`DeepSeek-V2-Lite-Chat-Q4_K_M.gguf`.

The upstream model card describes DeepSeek-V2-Lite as a 16B-parameter MoE
with 2.4B active parameters per token. Its architecture uses 2 shared experts
and 64 routed experts, selecting 6 routed experts per token. The Q4_K_M GGUF
file is approximately 9.65 GB. This is a substantially larger total parameter
count than the earlier 0.6B dense baseline while remaining feasible to attempt
on a standard 16 GB hosted CPU runner using memory-mapped weights.

Model facts: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat
Quantized GGUF and file size:
https://huggingface.co/tensorblock/DeepSeek-V2-Lite-Chat-GGUF

## What the workflow measures

1. Raw llama.cpp prompt processing and token generation with two CPU threads.
2. Model revision and downloaded file SHA-256.
3. Runner CPU, memory, and free disk.
4. A live llama.cpp CPU server with Jinja enabled.
5. An OpenAI-compatible tool-call request requiring the read-only
   `system.inspect` capability.
6. MatrixFlow tool-call validation, dispatch latency, server token counters,
   and end-to-end request timing.

The tool benchmark reports success only when the model returns a validated
tool call and MatrixFlow dispatches it successfully. A failure to emit a tool
call is a tool-capability test failure, not a successful agent benchmark.

## Important constraints

The 16B model's 2.4B active-parameter count does not mean only 2.4B parameters
must be stored. The full Q4 model file must be available to the runtime.
Memory mapping can reduce eager resident allocation, but disk paging may
reduce throughput substantially. The benchmark therefore records actual host
memory and must not infer speed from active parameter count.

This is a single-host CPU baseline, not distributed inference and not a
MatrixFlow acceleration claim. It is an intermediate step before attempting
Qwen3-30B-A3B Q4_K_M (approximately 18.6 GB), which requires a larger-memory
host or a deliberately engineered multi-host weight-placement strategy.

The DeepSeek-V2-Lite chat template and generic tool-call path are being tested
empirically. Do not assume tool compatibility from its MoE architecture.
