# MatrixFlow Petals four-runner model selection

## Decision: test TinyLlama 1.1B as the next four-worker candidate

The four-worker Petals model sweep on 2026-12-28 was not a valid comparison for BLOOM-1B1 or TinyLlama. Its workflow launched three model clients and twelve workers concurrently. The clients occupied runner slots while waiting for their routes. Artifact inspection showed only the first worker for a model had actually loaded its assigned blocks before the client timed out; later peer jobs exited when the client job had already failed. Therefore, those failures do not establish that BLOOM-1B1 or TinyLlama cannot run under Petals.

A dedicated single-model workflow now isolates TinyLlama 1.1B across exactly four workers:
- Workflow: `.github/workflows/matrixflow-petals-four-worker-tinyllama.yml`
- Commit: `607a94bfc1c884055e8e52bac1441130605e249e`
- Run: [52737881307](https://github.com/pirateal/MatrixFlow/actions/runs/52737881307)
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Petals partition: 22 transformer blocks, split 6 / 6 / 5 / 5 across four independent Ubuntu CPU workers.
- Client requests 16 generated tokens.
- The benchmark verifies all 22 blocks, four distinct worker peers, and that every worker processes each generated decode step.
- Transport remains Hivemind DHT + MatrixFlow static relay.

At ledger creation time, the run was queued/in progress because the separate Hermes 3 8B experiment was still consuming hosted runner capacity. No TinyLlama generation speed is claimed until the run completes.

## Recovered higher-speed Petals result: BLOOM-560M on two peers

Run [52077187339](https://github.com/pirateal/MatrixFlow/actions/runs/52077187339) completed with all 24 remote blocks served by two independent peers:
- HTTP generation: 16 tokens, 9.571 s, **1.672 end-to-end tokens/s**, **1.739 decode-only tokens/s**.
- WebSocket generation: 8 tokens, 4.881 s, **1.639 end-to-end tokens/s**, **1.775 decode-only tokens/s**.
- Time to first token was approximately 0.54–0.55 s.

This is the earlier higher-speed result the project should preserve as its proven fast Petals reference. It used two worker peers, not four.

The four-peer BLOOM-560M run [52086577114](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114) generated 8 tokens in 7.173 s (about **1.115 end-to-end tokens/s**) with all 24 blocks and all four workers confirmed. This directly shows that splitting this small model across four sequential peers reduced speed compared with two peers.

For a four-runner deployment where token speed is the priority, the best evidence-backed topology is therefore two Petals worker peers plus two additional runners for client/controller and warm standby or replica capacity. If all four machines must be active model peers, test a larger model such as BLOOM-3B or TinyLlama 1.1B and compare sustained decode speed; do not assume more peers are faster.

## Existing proven four-worker baseline: BLOOM-3B

Run [52095521857](https://github.com/pirateal/MatrixFlow/actions/runs/52095521857) completed a short distributed generation through four Petals CPU workers:
- Model: `bigscience/bloom-3b`
- Remote coverage: 30/30 transformer blocks across four peers.
- Four generated tokens.
- Time to first token: 2.292 s.
- Decode-only throughput: 1.116 tokens/s.
- End-to-end throughput: 0.803 tokens/s.
- The optional extended eight-token request failed with HTTP 500; do not treat it as a sustained 8-token benchmark.

This is the largest confirmed four-worker Petals model so far, but not the fastest model.

## BLOOM-560M scaling reference

Run [52087631670](https://github.com/pirateal/MatrixFlow/actions/runs/52087631670) generated 12 tokens using all 24 remote blocks:
- 1 peer: 2.006 end-to-end tokens/s.
- 2 peers: 1.917 end-to-end tokens/s.
- 4 peers: 1.198 end-to-end tokens/s.

This smaller model remains the current throughput reference, but the run was a different 1/2/4-peer setup and should not be directly equated with the four-worker BLOOM-3B setup.

## Why TinyLlama 1.1B next

- It is larger than BLOOM-560M while materially smaller than BLOOM-3B.
- It uses the Llama architecture already exercised by the Petals runtime.
- The earlier multi-model workflow's failure was a scheduling/route-readiness failure: worker logs show blocks loading only on the first peer, while other peer jobs exited after the client timed out. This is not a valid negative model-compatibility result.
- The dedicated workflow runs only one model, caps peer concurrency at four, and requests a longer 16-token sample.

## Acceptance criteria

1. All four worker jobs load their assigned blocks.
2. Client observes 22/22 remote blocks and exactly four worker peers.
3. Generation succeeds with at least 16 tokens.
4. Each worker records a successful span for every decode step.
5. Record time-to-first-token, decode-only tokens/s, end-to-end tokens/s, per-worker span timings, and generated text.
6. Compare against BLOOM-560M and BLOOM-3B only with matching prompt, output length, warm-up policy, and transport.



## 2026-12-30: Four-worker BLOOM-560M transport diagnosis

The completed run [52738902854](https://github.com/pirateal/MatrixFlow/actions/runs/52738902854) generated 16 tokens at 0.776 end-to-end tokens/s and 0.863 decode tokens/s. Its saved client and all four worker artifacts were inspected.

### Confirmed bottleneck evidence

- Each worker's six BLOOM-560M transformer blocks averaged approximately 15–21 ms of aggregate CPU kernel time per decode step (about 2.5–3.5 ms per block).
- The corresponding client-observed RPC span times averaged:
  - peer-0: 86.5 ms
  - peer-1: 574.4 ms
  - peer-2: 235.4 ms
  - peer-3: 214.4 ms
- Therefore the observed span wall time is much larger than measured transformer compute, especially on peer-1.
- All four worker logs recorded 16 `MFC_SERVER_PUSH_OUTPUTS` events, and every one reported `next_server_count=0` and `pushed=false`.
- The client gateway did calculate downstream candidates after prefill (`MFC_CLIENT_S2S_PUSH_PLAN` appeared), but no worker received a populated `next_servers` list and no server-to-server activation forwarding was observed.
- The decode path therefore still makes the client wait on each of the four sequential worker RPC spans. This is the primary confirmed architecture-level performance issue to fix.
- The measured worker CPU kernels are not currently the dominant part of the 1.16-second decode step. The next optimization must make server-to-server forwarding actually operate or otherwise remove the serial client-mediated round trips. Do not assume that setting `use_server_to_server=True` proves that forwarding is active.

### New larger-model experiment

- Added workflow: `.github/workflows/matrixflow-petals-four-worker-bloom7b1.yml`
- Model: `bigscience/bloom-7b1` (7.069B parameters, 30 transformer layers).
- Four-worker partition: 8 / 8 / 7 / 7 blocks.
- Uses FP16 weights/activations to fit the model on CPU workers; client dtype is now configurable via `MFC_TORCH_DTYPE` (default remains float32).
- Workflow run on the initial commit was cancelled by a subsequent shared-client-code update. The corrected run is [52741335540](https://github.com/pirateal/MatrixFlow/actions/runs/52741335540).
- No BLOOM-7B1 inference result is claimed until all four workers load, all 30 blocks route, and the client generates tokens successfully.

### Follow-up actions

1. Fix the Petals server-to-server metadata/forwarding path and assert actual `rpc_push` activity, not just client-side push-plan creation.
2. Repeat BLOOM-560M with identical four-worker placement and compare decode latency before/after.
3. Repeat SmolLM-135M as the low-compute control.
4. Complete BLOOM-7B1 FP16 four-worker inference and record memory, disk, worker kernel time, RPC span time, TTFT, decode speed, and end-to-end speed.
5. Avoid launching multiple heavy Petals workflows concurrently; earlier multi-model runs suffered from runner-slot starvation and are not valid model compatibility tests.


## Additional 2026-12-30 experiment updates

### BLOOM-7B1 dtype qualification

The first four-worker BLOOM-7B1 attempt (run [52741335540](https://github.com/pirateal/MatrixFlow/actions/runs/52741335540)) reached Petals DHT/relay startup on all four workers, but the server rejected FP16 on CPU before loading model blocks:

`ValueError: Type float16 is not supported on CPU. Please use --torch_dtype float32 or --torch_dtype bfloat16`

This is a runtime dtype constraint, not a model architecture or routing failure. The workflow has been changed to FP32, which is supported, and a second attempt is queued as [52741798816](https://github.com/pirateal/MatrixFlow/actions/runs/52741798816). The 7B model has not yet completed inference.

### Server-to-server forwarding bridge experiment

Added `run_server_ipfs_s2s.py` and workflow `.github/workflows/matrixflow-petals-four-worker-bloom560m-s2s.yml`, run [52741682692](https://github.com/pirateal/MatrixFlow/actions/runs/52741682692).

The bridge captures each incoming Petals inference-step metadata dictionary and preserves `next_servers`, `session_id`, `step_id`, and `pushed` through the server's `iterate_rpc_inference` generator output. It logs `MFC_SERVER_S2S_METADATA=PASS` when a downstream route is present. This directly tests the gap found in the baseline: client-side S2S plans existed, but all worker `_push_outputs` calls saw an empty `next_servers` list and no `rpc_push` calls occurred.

Acceptance criteria: all four worker jobs succeed, at least one upstream worker logs nonzero next_server_count, downstream workers log `MFC_SERVER_RPC_PUSH=PASS`, and the client completes generation. A mere bridge-installed message is not a pass.

### Contended repeat baseline

Run [52741335582](https://github.com/pirateal/MatrixFlow/actions/runs/52741335582) completed all four BLOOM-560M workers and generated 16 tokens, but measured only 0.511 end-to-end tokens/s. Its decode-step times had large 1.1–4.1 second spikes while multiple other Petals and worker-pool workflows were active. Treat this as a contention-affected diagnostic run, not a clean model-speed comparison. It reinforces the need to serialize heavy benchmark cohorts and record runner contention.

## 2026-12-30: Larger-model priority and integration safety

### Model choice

Prioritize `NousResearch/Hermes-3-Llama-3.1-8B` as the primary quality-oriented four-worker target. It is a Llama 3.1 8B model, uses the Llama architecture implemented by Petals, has 32 transformer blocks, and the existing four-worker workflow already validates its configuration, tokenizer, sharded weight index, and tool prompt. Its partition is 8 / 8 / 8 / 8 blocks. At FP32, raw parameter storage is roughly 32 GB total, or about 8 GB per equal shard before runtime overhead. The previous attempt did not produce a successful end-to-end generation; worker logs show transformer blocks did execute, but `_push_outputs` still reported `next_server_count=0`. Treat that run as a routing/transport failure, not proof that the model is unsupported.

Use `bigscience/bloom-7b1` as the immediate large-model control because the dedicated four-worker FP32 workflow is already queued. Its first FP16 attempt failed because CPU PyTorch does not support that dtype on this runtime. Do not repeat FP16 on CPU.

After the Llama/Hermes path is healthy, add `tiiuae/falcon-7b-instruct` as a second architecture comparison. Petals v2.2.0 added Falcon support, so this gives a useful test beyond BLOOM and Llama. First run a small preflight for model config, tokenizer, block count, weight shard map and CPU memory fit before launching four workers. Avoid Qwen2.5 or other architectures until Petals' model implementation compatibility is explicitly validated; a similar parameter count does not imply a supported Petals architecture.

### Integration and merge status

The current integration work remains on `cache-aware-matrixflow-lab`. A direct PR from this branch to `main` is unsafe: GitHub reports the branch has diverged substantially (811 commits ahead and 350 behind), and the comparison contains hundreds of unrelated networking, agent, storage and compute experiments. Do not merge that entire branch into `main`. Keep the Petals work together on the lab branch and later prepare a narrowly scoped integration branch/PR containing only the required Petals runtime, gateway, diagnostics, workflows and documentation.

### Immediate execution order

1. Let the dedicated four-worker BLOOM-560M S2S metadata bridge test finish and require actual nonzero downstream `next_servers` plus downstream `rpc_push` events.
2. Let the four-worker BLOOM-7B1 FP32 run finish; confirm every worker loaded its assigned shard and the client generated tokens.
3. Re-run Hermes 3 8B on four workers using the proven corrected forwarding path, not the old client-mediated path.
4. Only after that compare Falcon 7B as an alternate Petals-supported architecture.
5. Run one heavy Petals swarm at a time. Earlier concurrent experiments consumed worker slots while clients waited for peers, making the resulting throughput figures invalid.

## 2026-12-30: 64GB aggregate RAM capacity experiment — OpenLLaMA 13B

Added a dedicated four-worker capacity workflow:
- Workflow: `.github/workflows/matrixflow-petals-four-worker-openllama13b.yml`
- Gateway: `experiments/petals-eight-worker/petals_api_gateway_openllama13b.py` (forces the model author's recommended slow Llama tokenizer).
- Run: [52742953564](https://github.com/pirateal/MatrixFlow/actions/runs/52742953564)
- Model: `openlm-research/open_llama_13b`, a public Apache-2.0 Llama-compatible 13B checkpoint.
- Architecture: 40 transformer blocks, hidden size 5120.
- Four-worker split: 10 / 10 / 10 / 10 blocks.
- Precision: BF16 for CPU execution. The workflow first validates a CPU BF16 matrix multiplication and the Petals Llama architecture before starting workers.
- Resource target: four independent 16GB runners (64GB aggregate RAM). BF16 model weights are approximately 26GB decimal total (~6.5GB per worker before runtime and KV cache), leaving headroom for the worker processes. This does not make RAM physically pooled; each worker must fit its own shard.
- Each worker limits attention cache to 256 tokens, inference sequence length to 64 and batch size to 8 to avoid reserving Petals' much larger default KV cache.
- Per-worker model shard files are derived from `pytorch_model.bin.index.json` in preflight. The workflow increases Petals disk cache allowance to 24GB and removes unused runner toolchains before loading.
- The client uses the generic four-peer gateway and requires all 40 blocks, four distinct peers, every peer active on every decode step, and at least one generated token (requests 16).

At commit time, run [52742953564](https://github.com/pirateal/MatrixFlow/actions/runs/52742953564) was queued; no generation result or throughput claim is made yet. The model is a base language model, not an instruction-tuned chat model, so this run is specifically a distributed capacity and performance test.

### 64GB model-size boundary

A 13B BF16 model is a sensible first target for four 16GB CPU workers. A 30B BF16 model would require roughly 60GB of weights, around 15GB per worker before PyTorch, activations, KV cache and temporary checkpoint-loading memory. That is likely too close to the 16GB per-runner ceiling with the current Petals loader. Do not launch 30B until the 13B run reports actual peak RSS and the checkpoint-loading peak is understood. Falcon-40B and larger models would require a validated CPU quantization path; Petals' built-in INT8/NF4 quantization is primarily intended for GPU memory and must not be assumed to work on CPU.
