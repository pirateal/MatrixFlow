# MatrixFlow Two-Node Best-Available CPU Token Benchmark

**Workflow:** [MatrixFlow Two-Node Best-Available CPU Token Benchmark](../.github/workflows/matrixflow-five-xeon-token.yml)  
**Branch:** `matrixflow-five-xeon-token-v1`  
**Acquisition window:** hard 300-second selection window  
**Target cohort:** two distinct x86-64 CPU runner VMs, ranked by a short native CPU benchmark.

## Objective

Acquire the best two available CPU machines from a maximum of two candidates within five minutes. Do not wait for one exact Xeon SKU or cache size. Inventory every candidate that reports during the window, rank eligible machines, and select the two distinct runner allocations.

## Qualification and ranking

A candidate must expose:
- x86-64 architecture;
- at least four logical CPUs;
- at least 8 GiB usable RAM after visible cgroup limits;
- at least 10 GiB free root disk.

Exactly two Ubuntu 24.04 candidate jobs are used to reduce runner demand. The coordinator is the only additional runner; it builds the toolchain itself after worker selection. Every candidate report includes CPU model, logical CPU count, guest-visible L3 cache groups and capacity, usable/available RAM, free disk, and a one-second native 64-bit integer-mixing benchmark. Selection ranks by measured single-thread benchmark throughput, then logical CPUs, usable RAM, and visible L3 cache. The original Xeon 6975P-C / 480 MiB L3 target remains a recorded preference, not a hard gate.

The acquisition coordinator waits no longer than 300 seconds for candidate reports, then selects the top two distinct runner IDs among reports received by the deadline. GitHub runner allocation and job scheduling are external dependencies; if fewer than two usable distinct machines report in time, the run fails with an explicit shortfall rather than silently extending the window.

## Retaining the two allocations

Selected candidate jobs remain alive on their original VMs. Each starts a loopback-only llama.cpp RPC server with four worker threads and connects outward through an authenticated, fingerprint-pinned Chisel reverse tunnel carried over a Cloudflare Quick Tunnel. Non-selected jobs exit. The selected two stay allocated through model download, inference, and per-worker graph-compute proof collection.

The coordinator also builds and publishes the pinned toolchain after the five-minute worker selection. The workflow therefore uses at most three runner jobs total: one coordinator plus two candidate workers. There is no separate builder runner.

## Model and benchmark

- Model: Qwen2.5-32B-Instruct Q4_K_M GGUF.
- Model file is downloaded once by the coordinator and SHA-256 recorded.
- Context: 512 tokens; default generation: 64 tokens.
- Two RPC devices with equal tensor split.
- Four configured server threads per worker: 8 total configured worker threads.
- CPU-only backend; no GPU assumed.

The test records model-load evidence, prompt and decode throughput, generated-token count, wall time, and graph-compute evidence from each selected worker. Configured threads are not presented as measured CPU saturation.

## Security and limitations

RPC servers bind only to loopback. Each worker receives a unique random password encrypted to the coordinator's ephemeral RSA public key; the coordinator pins the Chisel fingerprint. No raw RPC listener is exposed publicly.

CPU, cache, RAM, and disk values are guest-visible VM measurements. They do not prove exclusive access to physical host resources. The one-second integer benchmark is a quick ranking signal, not a full CPU benchmark suite.

## Acceptance

A complete pass requires two distinct selected runner IDs, two authenticated RPC endpoints, verified Qwen2.5-32B token generation, and at least one graph-compute command in each worker's server log. If the five-minute window yields fewer than two qualified hosts, report the count and stop rather than waiting longer.
