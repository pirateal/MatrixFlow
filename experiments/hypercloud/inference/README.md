# HyperCloud distributed CPU inference experiment

This experiment builds the CPU-only `llama.cpp` benchmark independently on four
GitHub-hosted workers (two Ubuntu x86-64 and two Ubuntu ARM64), downloads the
same Qwen2.5-0.5B-Instruct Q4_K_M GGUF model, and measures 128-token generation
with four CPU threads and three repetitions per worker.

A separate Ubuntu x86-64 job supplies a one-worker reference. The aggregation
job sums the measured throughput of the four independent replicas and compares
it with that reference.

## What this does prove

- Four independently provisioned CPU machines can execute real LLM decoding
  concurrently.
- The model bytes are identical across workers (SHA-256 checked).
- CPU-only llama.cpp builds are used; GPU backends are disabled at build time
  and GPU layer offload is set to zero.
- The combined replica throughput can be compared with one worker.

## What this does not prove

- It does not split one model across machines.
- It does not reduce the latency of one request by itself.
- The individual token-generation loops are local to each worker; GitHub Actions
  schedules the jobs and artifacts carry results to the aggregator. This is
  a first throughput baseline, not yet a direct HyperCloud Mux-dispatched
  inference workload.

Next experiment: route inference tasks through the existing authenticated
MatrixFlow HardwarePool/Mux fabric, then compare scheduler overhead with this
replica baseline. Only after that should we test llama.cpp RPC model splitting;
its upstream documentation currently describes the RPC backend as a fragile,
insecure proof of concept and warns against exposing it on open networks.
