# Petals inference speed diagnosis — 2027-01-01

Branch: `matrixflow-hypercloud-distributed-ai-v1`

## Executive finding

The previously measured 1.1–1.3 tokens/s is not evidence of a broken inference loop. It is consistent with Petals' documented latency profile for interactive, single-sequence inference over a network. However, MatrixFlow's benchmark setup also deliberately constrained CPU parallelism to one thread per process and forced relay-based transport in the four-worker BLOOM-560M run. These settings mean the reported numbers are not a fair measure of the available CPU hardware's best performance.

The dominant observed cost is the per-token sequential remote execution across worker stages, with CPU compute also constrained. The next benchmark must isolate those costs before claiming a performance ceiling.

## Direct evidence from completed runs

### Four-worker BLOOM-560M

Workflow: [52086577114](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114)

- Model: `bigscience/bloom-560m`, FP32, CPU-only.
- Four workers, six of 24 transformer blocks each.
- Generated 8 tokens in 7.172614 seconds: 1.115 tokens/s end-to-end (about 0.897 s/token).
- `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)` are explicit in the client.
- All worker launch environments set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`.
- Worker command explicitly sets `--num_handlers 1 --sender_threads 1 --max_batch_size 1`.
- The workflow set `MFC_REQUIRE_RELAY_CIRCUIT=1`, so the test required relay circuits rather than qualifying direct peer connectivity.
- The client trace records four distinct six-block worker streams per decode step. In the first decode step, stream yields arrived at 09:15:57.413, 09:15:57.690, 09:15:57.952, and 09:15:58.042; the token was returned at 09:15:58.220. Later cached decode steps repeatedly took about 0.80 seconds each. This is strong evidence that the four remote stages and their per-stage compute/communication costs dominate the token interval.
- A full synthetic hidden-state forward through all remote blocks took 1.993358 seconds (a separate diagnostic from the cached token decode).

### Two-worker BLOOM-1.1B BF16

Workflow: [52083745047](https://github.com/pirateal/MatrixFlow/actions/runs/52083745047)

- Model: `bigscience/bloom-1b1`, BF16, CPU-only.
- Two workers, 12 of 24 blocks each.
- 8 tokens in 6.086427 seconds: 1.314400 tokens/s end-to-end; decode-only 1.294916 tokens/s; TTFT 0.679789 seconds.
- Client explicitly sets `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)`.
- Environment explicitly sets OMP, MKL and OpenBLAS threads to one.
- `nproc` reported one available CPU to the job, despite the host CPU model string being AMD EPYC 9V45 96-Core. This needs a proper cpuset/cgroup quota probe in the next run before assuming the runner can actually use four cores.
- The run's CPU flags include AVX-512 BF16, but the test did not compare thread counts or precision alternatives.

## Root-cause assessment

1. **Per-token network/stage latency — high confidence.** Petals' own FAQ explains that single-sequence inference is mainly limited by client/server latency, not bulk bandwidth. The BLOOM-560M trace shows a sequential stream response from each of four worker ranges during every decode step. Each token must traverse the complete layer sequence; the next token cannot be generated until that forward pass completes.
2. **Relay routing — high confidence for the four-worker run.** That workflow required relay circuits. A relay adds another network leg and makes the actual round-trip path more expensive than a direct peer connection. The separate relay probe measured TCP connection establishment times, not inference RTT, so those values must not be treated as per-token latency measurements.
3. **CPU parallelism was artificially restricted — confirmed.** Both client and server configurations pin PyTorch and BLAS/OpenMP thread pools to one. The worker launcher also allows one inference handler and one sender thread. This is a conservative qualification configuration, not a tuned performance configuration. `nproc=1` on the two-worker client indicates the next run must inspect `/proc/self/status`, `/sys/fs/cgroup/cpu.max`, `cpuset.cpus.effective`, and `lscpu -e` before increasing thread counts.
4. **Four worker stages vs two — likely material.** The 560M run needs four remote stage responses per token, while the larger 1.1B model uses two workers and achieves a slightly higher token rate. This strongly suggests that reducing sequential network hops can outweigh the benefit of distributing work across more machines.
5. **Benchmark sample is short.** Eight generated tokens are enough to prove functional inference, but not enough for a robust steady-state performance claim. Use a warm-up followed by at least 64–128 measured tokens, report TTFT separately, and repeat each configuration.

## What the current results do and do not mean

The 1.1–1.3 tokens/s figures are real measured rates, but they are not an upper bound on MatrixFlow or on distributed inference generally. They are Petals CPU results with single-threaded workers and WAN/relay-style routing. Petals maintainers have historically described roughly one second per token as typical for interactive inference, with latency and the number of sequential server hops being key tuning factors.

The BLOOM-560M and BLOOM-1.1B results demonstrate that a model can be split and executed across machines. They do not demonstrate that adding servers makes one interactive stream faster.

## Recommended controlled benchmark sequence

Run all configurations against the same model, prompt, token count, and worker hardware; keep a hard 10-minute job timeout.

1. **Runner resource probe:** log CPU affinity, cgroup CPU quota, effective cpuset, RAM, CPU model, NUMA, AVX2/AVX-512/BF16 flags, and actual PyTorch intra/inter-op thread counts on every worker and client.
2. **Single-worker baseline:** host all possible blocks on one worker if memory permits. Measure local worker block-forward time and end-to-end decode rate.
3. **Two-worker direct-peer test:** 12+12 contiguous layers, no relay if reachable. Record per-stage request/response duration, direct RTT, and per-token time.
4. **Two-worker relay test:** identical workload and hardware, force relay. This isolates relay penalty.
5. **Four-worker direct-peer test:** 6+6+6+6 blocks. Compare to the two-worker case to quantify the cost of extra sequential stages.
6. **CPU thread sweep:** test 1, 2 and 4 intra-op threads (only within the measured cgroup quota), and report the fastest stable setting. Do not assume more threads is always faster.
7. **Precision sweep:** compare FP32 and BF16 on CPUs that report AVX-512 BF16; validate output correctness and model quality before treating speed as a win.
8. **Long steady-state test:** warm up, then measure 64–128 tokens; report TTFT, median/p95 time per output token, decode tok/s, CPU utilization and network bytes.
9. **Concurrency test:** separately measure aggregate tokens/s with 2, 4 and 8 simultaneous sessions. Batching/handler tuning can improve total throughput without necessarily improving one user's token latency.

## Strategic implication for MatrixFlow

Petals is useful for proving that larger models can be hosted across independent machines. It is not necessarily the best runtime for fast interactive inference over general-purpose Internet links.

For a CPU-first MatrixFlow path, benchmark quantized GGUF models with llama.cpp RPC as a separate experimental backend. Its official RPC implementation can expose remote CPU or accelerator devices and split model weights/KV cache across them, but the project explicitly labels RPC proof-of-concept, fragile and insecure; only test it on MatrixFlow's private authenticated network, never on an exposed public port. Compare it against Petals using the same model family and identical prompt/token workloads.

For higher interactive speed, prioritize direct low-latency links, fewer sequential stage boundaries, larger contiguous layer partitions, and optimized local CPU kernels. Use pipeline batching to improve aggregate throughput, but do not confuse that with single-session tokens/s.

## External technical references

- Petals FAQ: client/server latency is the main bottleneck for single-sequence inference; bulk throughput matters more for parallel requests and fine-tuning.
- Petals issue #240: maintainers explain that about 1 s/token is typical for interactive inference and that reducing sequential server hops and connection latency is the main tuning route.
- vLLM parallelism guidance: multi-node deployments combine tensor and pipeline parallelism, with the parallelism choice depending on the interconnect and hardware topology.
- llama.cpp RPC README: remote CPU devices and model/KV distribution are supported experimentally, but RPC is explicitly fragile and insecure on open networks.

No changes were made to `main`; this diagnosis is documented on the isolated HyperCloud branch.
