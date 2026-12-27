# MatrixFlow Five-Node Best-Available CPU Token Benchmark

**Workflow:** [MatrixFlow Five-Node Best-Available CPU Token Benchmark](../.github/workflows/matrixflow-five-xeon-token.yml)  
**Branch:** `matrixflow-five-xeon-token-v1`  
**Acquisition window:** hard 300-second selection window  
**Target cohort:** five distinct x86-64 CPU runner VMs, ranked by a short native CPU benchmark.

## Objective

Acquire the best five available CPU machines from a maximum of 20 candidates within five minutes. Do not wait for one exact Xeon SKU or cache size. Inventory every candidate that reports during the window, rank eligible machines, and select the top five distinct runner allocations.

## Qualification and ranking

A candidate must expose:
- x86-64 architecture;
- at least four logical CPUs;
- at least 8 GiB usable RAM after visible cgroup limits;
- at least 10 GiB free root disk.

The 20 candidate slots are split across ten Ubuntu 24.04 and ten Ubuntu 22.04 runners to test whether the image pools expose different available hardware. GitHub-hosted standard runners do not expose a user-selectable geographic region, so the workflow varies runner image rather than pretending to pin a region. Every candidate report includes CPU model, logical CPU count, guest-visible L3 cache groups and capacity, usable/available RAM, free disk, and a one-second native 64-bit integer-mixing benchmark. Selection ranks by measured single-thread benchmark throughput, then logical CPUs, usable RAM, and visible L3 cache. The original Xeon 6975P-C / 480 MiB L3 target remains a recorded preference, not a hard gate.

The acquisition coordinator waits no longer than 300 seconds for candidate reports, then selects the top five distinct runner IDs among reports received by the deadline. GitHub runner allocation and job scheduling are external dependencies; if fewer than five usable distinct machines report in time, the run fails with an explicit shortfall rather than silently extending the window.

## Retaining the five allocations

Selected candidate jobs remain alive on their original VMs. Each starts a loopback-only llama.cpp RPC server with four worker threads and connects outward through an authenticated, fingerprint-pinned Chisel reverse tunnel carried over a Cloudflare Quick Tunnel. Non-selected jobs exit. The selected five stay allocated through model download, inference, and per-worker graph-compute proof collection.

The temporary builder and coordinator are control-plane jobs and are not counted among the five compute workers.

## Model and benchmark

- Model: Qwen2.5-32B-Instruct Q4_K_M GGUF.
- Model file is downloaded once by the coordinator and SHA-256 recorded.
- Context: 512 tokens; default generation: 64 tokens.
- Five RPC devices with equal tensor split.
- Four configured server threads per worker: 20 total configured worker threads.
- CPU-only backend; no GPU assumed.

The test records model-load evidence, prompt and decode throughput, generated-token count, wall time, and graph-compute evidence from each selected worker. Configured threads are not presented as measured CPU saturation.

## Security and limitations

RPC servers bind only to loopback. Each worker receives a unique random password encrypted to the coordinator's ephemeral RSA public key; the coordinator pins the Chisel fingerprint. No raw RPC listener is exposed publicly.

CPU, cache, RAM, and disk values are guest-visible VM measurements. They do not prove exclusive access to physical host resources. The one-second integer benchmark is a quick ranking signal, not a full CPU benchmark suite.

## Acceptance

A complete pass requires five distinct selected runner IDs, five authenticated RPC endpoints, verified Qwen2.5-32B token generation, and at least one graph-compute command in each worker's server log. If the five-minute window yields fewer than five qualified hosts, report the count and stop rather than waiting longer.
