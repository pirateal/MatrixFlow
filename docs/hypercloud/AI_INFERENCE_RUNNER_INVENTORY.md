# HyperCloud AI Inference — Runner Inventory and First Model Probe

**Observed:** 2027-01-01  
**Source run:** GitHub Actions run [53129199550](https://github.com/pirateal/MatrixFlow/actions/runs/53129199550)  
**Branch:** `matrixflow-hypercloud-distributed-ai-v1`  
**Purpose:** Capture actual ephemeral runner hardware and first Gemma 3 1B CPU inference probe.

## Four-worker hardware inventory

All four GitHub-hosted workers reported Ubuntu 24.04 / x86-64 and four logical CPUs. The values below were read from each runner's uploaded `lscpu`, `/proc/meminfo`, and inventory artifacts, not inferred from the advertised runner class.

| Worker | CPU model | vCPU | Guest RAM total | RAM available at inventory | L2 cache | L3 cache |
|---|---|---:|---:|---:|---:|---:|
| worker-01 | Intel Xeon 6975P-C | 4 | 16.46 GB | 15.37 GB | 2 × 4 MiB | 480 MiB |
| worker-02 | Intel Xeon Platinum 8573C | 4 | 16.76 GB | 15.71 GB | 2 × 4 MiB | 260 MiB |
| worker-03 | Intel Xeon 6975P-C | 4 | 16.46 GB | 15.40 GB | 2 × 4 MiB | 480 MiB |
| worker-04 | AMD EPYC 7763 | 4 | 16.76 GB | 15.68 GB | 2 × 1 MiB | 32 MiB |

The four guests expose 16 logical CPUs and approximately 66.45 GB (61.88 GiB) of guest-visible RAM in aggregate, with 62.16 GB available at the time of inventory. Summed reported L3 cache is 1,252 MiB (about 1.22 GiB). This sum is a topology inventory only: it is not a shared cache, does not imply exclusive physical cache ownership, and does not mean one process can address another worker's cache.

All workers also reported 3 GiB swap. Worker hardware is heterogeneous even though the guest-visible vCPU and RAM allocations are similar. This is useful evidence for capability-aware placement: the two 6975P-C guests report 480 MiB L3 each, the 8573C guest reports 260 MiB, and the EPYC 7763 guest reports 32 MiB.

## Network and RPC preflight

Run 53129199550 demonstrated:

- Four authenticated MatrixFlow overlay workers reached `OVERLAY_IPV4_ALL_TO_ALL_PASS`.
- Worker-01 completed TCP reachability checks to all three remote RPC endpoints:
  - `10.239.0.12:50052`
  - `10.239.0.13:50052`
  - `10.239.0.14:50052`
- llama.cpp `--list-devices` discovered all three remote RPC devices, reporting approximately 15.7–15.98 GiB available on each remote device.

These checks prove overlay connectivity and RPC endpoint/device discovery. They do not, by themselves, prove that model weights were assigned to remote devices.

## Model download and local baseline probe

The controller worker downloaded `bartowski/google_gemma-3-1b-it-GGUF/google_gemma-3-1b-it-Q4_K_M.gguf`.

- File size: 806,058,496 bytes.
- SHA-256: `12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d`.
- The single-host CPU baseline completed generation and emitted a response.
- The captured llama.cpp summary reported Prompt: 119.8 tokens/s and Generation: 24.8 tokens/s.

The workflow was marked failed because its old parser only recognized the legacy `eval time (... tokens per second)` text. The installed llama.cpp build emitted the newer interactive summary `[ Prompt: 119.8 t/s | Generation: 24.8 t/s ]`. The model download and baseline inference themselves succeeded. The distributed inference phase was not reached in that run.

## Follow-up correction

- Updated `experiments/distributed_llm/run_comparison.py` to parse both current interactive summaries and legacy timing output.
- Added parser regression tests in `experiments/distributed_llm/test_run_comparison.py`.
- Added those tests as a preflight step in `.github/workflows/matrixflow-hypercloud-distributed-gemma3.yml`.
- Changed workflow concurrency to queue a new run rather than cancelling an active four-worker experiment.

The next qualification run must complete the baseline and RPC-distributed generation, save `devices.txt`, `distributed.log`, and `inference.json`, and explicitly verify remote device placement. Do not report distributed tokens/s until that evidence exists.

## Interpretation

The runner pool offers a surprisingly useful cache mix for MatrixFlow experiments, especially the two 480 MiB L3 Xeon guests and the 260 MiB Xeon guest. However, this experiment uses short-lived hosted VMs and should be treated as a benchmark cohort, not persistent cloud capacity. The first useful AI service should still begin with replicated full-model inference for throughput and fault tolerance; llama.cpp RPC sharding remains a separate model-fit experiment.


## Petals / Transformers pipeline comparison

A separate four-peer Petals experiment uses `bigscience/bloom-560m`, assigning six transformer blocks to each of four CPU peers (24 blocks total). This is a comparative pipeline-parallel experiment; it uses Petals DHT/bootstrap and relay infrastructure rather than the MatrixFlow private overlay, so it is not yet the Hypercloud-native transport implementation.

- Run `53130600442` first exposed a malformed NumPy constraints-file newline (`numpy==1.26.4\\\\n`); corrected in the workflow.
- Run `53130713704` then exposed doubled shell line-continuation backslashes in the peer launch command. As a result, server arguments were interpreted as separate shell commands, and the client could not discover peers through the DHT.
- The shell continuation was corrected in commit `9e3903d23be32484316bcda4eaa622d79d13f634`.
- Follow-up run `53130901246` was queued at the time this note was written.

These are workflow-launch defects, not evidence that the BLOOM model or Petals transformer pipeline itself failed inference. The next run must demonstrate all four peers loaded their assigned blocks, report complete remote block coverage, and generate tokens before this path can be considered qualified.
