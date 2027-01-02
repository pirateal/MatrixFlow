# MatrixFlow KVM Ollama 8-vCPU inference benchmark

## Objective

Test whether Ollama can use an 8-vCPU KVM guest and whether increasing its CPU thread setting from 4 to 8 improves inference throughput.

## Test design

- Ubuntu 24.04 KVM guest configured with 8 vCPUs and 8 GiB RAM.
- CPU-only guest: no GPU passthrough and no CUDA.
- Ollama with Qwen 2.5 3B.
- Fixed prompt, context size, deterministic temperature/seed, and 128-token generation target.
- One warm-up request, then three repetitions each at 4 and 8 inference threads.
- Record prompt-processing and generation tokens/second from Ollama-reported durations.
- Sample the QEMU process CPU time during inference to estimate host CPU cores consumed by the guest.

## Interpretation

Eight visible guest vCPUs do not imply eight physical host cores. Interpret tokens/second alongside the host CPU quota and QEMU process CPU accounting. A faster 8-thread result demonstrates useful parallelism on the available host, not eight dedicated physical cores.

## Results

Pending GitHub Actions run. The workflow uploads benchmark output and guest serial logs as artifacts.
