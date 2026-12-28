# MatrixFlow MoE Runtime, KV Cache and Tool Control v1

This branch adds a system-level layer above the existing MatrixFlow MoE
projection experiments. It targets large sparse language models, long context,
expert residency and tool-call orchestration.

## Target architectures

Two representative profiles are included:

- Mixtral 8x7B: 32 layers, hidden size 4096, 8 KV heads, 8 experts, top-2.
- OLMoE 1B-7B: 16 layers, hidden size 2048, 16 KV heads, 64 experts, top-8.
- Qwen3-30B-A3B-Instruct-2507: 48 layers, hidden size 2048, 4 KV heads, 128 experts, top-8; published context support up to 256K.

The dimensions are planning profiles. Verify the exact checkpoint revision's
config before loading it. The tool-call controller is model-agnostic: a model
adapter must translate the model's chat template and output tokens into
structured tool-call events. Qwen3-30B-A3B-Instruct-2507 is the preferred
large-model target because its model card describes improved tool usage and
256K long-context support.

## Implemented

### Paged KV capacity model

- KV bytes/token derived from layers, K/V, KV heads, head dimension and dtype.
- Fixed-size pages with local-memory, host-DRAM, NVMe and remote-memory tiers.
- Prefix-page sharing across sequences.
- Copy-on-write when a sequence appends to a shared partial page.
- Explicit capacity failures and per-tier byte accounting.
- Large-context accounting without allocating model-sized KV payloads.

### Bounded KV page payload store

`kv_payload_store.py` adds actual bounded page bytes alongside the existing metadata allocator:

- `KVPagePayloadStore` supports fixed-slot memory bytearrays and local file-backed `mmap` storage.
- `PagedKVPayloadCache` connects the byte store to `PagedKVCache`, with per-token append, token/sequence reads, page-boundary allocation, prefix sharing, partial-prefix copying, reference-counted release and bounded capacity.
- The tests cover memory and file-backed round trips, a page crossing, shared full-page references, partial-prefix isolation, release and explicit capacity failure.
- The two-token Qwen3 decode now serializes the actual rotated K and V tensors into BF16 payload bytes, appends them sequentially, and reads the bytes back from a file-backed page.

On the pinned BOS + `Hello` run, the store wrote and verified 4,096 bytes (2,048 bytes per token for one layer), byte-for-byte. With 16 tokens per page, it allocated one 32 KiB page and reported 28 KiB of unused space as internal fragmentation. The mmap is local file-backed storage; it is not evidence of NVMe performance or remote-tier movement.

The `CacheTier` placement field remains a capacity/placement model. The payload backend currently has bounded memory and local file-backed modes; it does not yet implement separate host, NVMe or remote payload transports.

### MoE dispatch and expert residency

- Deterministic top-k routing and normalized selected-expert weights.
- Batch dispatch grouped by expert.
- LRU model of resident expert weight banks.
- Round-robin expert-to-worker placement and per-layer dispatch traffic estimates.
- INT4 expert-bank byte estimates, with scales and metadata called out separately.

### Tool-call control plane

- Structured tool-call events and bounded multi-step controller.
- Qwen3/Hermes raw-text adapter supporting multiple tool calls in one assistant turn.
- Qwen3 tool results are returned in special user messages before generation resumes.
- Strict allowlist and argument validation.
- No model-generated Python, shell, or arbitrary code execution.
- Demo calculator is a local deterministic tool only.
- Intended hardware boundary: NPU emits a tool-request event; a host/service
  tool broker validates and executes approved tools; results return as tokens
  for the NPU to resume generation.

## Run on a CPU runner

    cd experiments/moe_runtime_kv_tool
    python -m unittest -v test_runtime test_kv_payload_store
    python experiments/moe_runtime_kv_tool/benchmark_runtime.py

The benchmark includes a 128K-token Mixtral and 256K-token Qwen3 KV capacity
simulation. Mixtral FP16 KV is 128 KiB/token (16 GiB at 128K). Qwen3-30B-A3B
FP16 KV is 96 KiB/token (24 GiB at 256K). These are capacity estimates, not an
allocated cache or measured runtime. At 256K, hypothetical INT8 and packed
4-bit KV would reduce the Qwen cache to 12 GiB and 6 GiB respectively; neither
format is implemented or quality-validated here. The Qwen model card reports 30.5B total,
3.3B activated parameters, 128 experts with 8 active, and 256K context support.


### Real checkpoint metadata inspection

`checkpoint_metadata.py` now inspects the pinned public Qwen3-30B-A3B-Instruct-2507 revision
`0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` without downloading model
weights. It fetches `config.json`, `model.safetensors.index.json`, then uses HTTP byte-range requests to
read only each shard's Safetensors header. The check cross-validates every indexed
tensor name against its actual shard header, checks Q/K/V/O projection dimensions,
checks the router dimensions, and verifies all 48 × 128 expert groups and their
gate/up/down projection shapes. Requests that do not honor byte ranges are
rejected before any model payload is read.

Run local unit tests with:

    cd experiments/moe_runtime_kv_tool
    python -m unittest -v test_checkpoint_metadata

The GitHub Actions gate includes both deterministic parser tests and a live
metadata-only check against the pinned upstream checkpoint. It deliberately does
not download or instantiate the 61 GB model. This gate validates checkpoint
layout and tensor inventory; it does not yet perform expert tensor execution.


### Bounded real expert execution

`checkpoint_expert_smoke.py` fetches only layer 0 / expert 0's gate,
up and down matrices from the pinned checkpoint, using Safetensors byte offsets
and strict HTTP range requests. It converts the source BF16 tensors to FP32 and
runs a deterministic single-token SwiGLU expert path on the CPU:

    gate = SiLU(gate_proj @ x)
    hidden = gate * (up_proj @ x)
    output = down_proj @ hidden

For the Qwen3 profile this test reads exactly 9 MiB of weight payload, rather
than downloading any of the 61 GB checkpoint. It checks each tensor's name,
shape, dtype, byte count and SHA-256, then verifies that the output is finite
and has the expected 2048-element shape. This is a bounded one-expert kernel
smoke test, not full-model inference or a performance benchmark.

Run it on a CPU machine with NumPy installed:

    python experiments/moe_runtime_kv_tool/checkpoint_expert_smoke.py \
      --layer 0 --expert 0


## Verified checkpoint work

Pinned Qwen3 revision: 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe.

The GitHub CPU runner has now verified:

- config.json and model.safetensors.index.json against the immutable checkpoint revision.
- All 16 shard headers, and every indexed tensor name against the header of its assigned shard.
- The expected Q/K/V/O projection shapes and router shape.
- All 6,144 layer/expert groups and 18,432 individual gate/up/down projection tensors.
- One real expert (layer 0, expert 0): its three BF16 tensors were range-fetched by their Safetensors offsets (9,437,184 bytes total), converted to FP32, and executed as a single-token SwiGLU MLP on CPU. The output was finite with shape [2048].
- One complete sparse layer (layer 0): the real BF16 router selected top-8 experts [119, 72, 51, 107, 46, 17, 85, 1] from a deterministic seeded synthetic activation. The runner fetched the router plus only those experts' gate/up/down tensors (72.5 MiB total), computed all eight expert outputs, and combined them with the configured routing weights. The resulting 2048-element output was finite (FP32 norm 0.004582760389894247).

Latest complete workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52292025489 (10 jobs passed, including two-token sequential decode with non-zero RoPE and KV-cache updates).

The expert smoke uses a deterministic synthetic input vector and real checkpoint weights. It is a real single-expert compute test, not a full transformer forward pass or a performance benchmark.

### MatrixFlow signed-INT4 and shared-lattice accuracy test
### Expert-local bases and rank sweep

Using independent per-expert bases at rank 8 improved the compact diagnostic storage to 45.18× smaller than BF16, but end-to-end relative L2 error remained 98.44%. A rank sweep found:

- Rank 16: 5.30× smaller, 59.23% relative L2 error.
- Rank 32: 2.27× smaller, 7.49% relative L2 error, cosine 0.99724.

The rank-32 normal quality selector selected `shared_expert_lattice_plus_int4_residual` for gate, up and down. It retained the 7.49% single-token output error at 33.23 MB total, compared with 9.54% at 19.46 MB for plain signed INT4. This is a promising one-layer candidate, but still needs held-out activation batches and additional layers before it can be selected for inference.

Latest validation: https://github.com/pirateal/MatrixFlow/actions/runs/52286772256



### Actual per-token routing: two-token sparse execution

`checkpoint_dynamic_route_smoke.py` reruns the real Qwen3 layer-0 router independently for two deterministic synthetic activation vectors. The first selects experts `[119, 72, 51, 107, 46, 17, 85, 1]`; the second selects `[120, 39, 13, 20, 29, 80, 62, 47]`. It range-fetches only the union of those 16 experts (48 projection tensors, 144 MiB); it does not download the full checkpoint.

The test then performs each token's own routed top-8 computation against the BF16 reference. Across the two tokens, the rank-32 expert-local lattice + INT4 residual hybrid achieved 8.80% relative L2 error and 0.99622 cosine similarity, compared with 11.03% and 0.99395 for plain INT4. It improved the relative L2 error on both individual tokens.

Working-set storage for the 16-expert union was 66,453,504 bytes for the hybrid (2.27× smaller than BF16) versus 38,928,384 bytes for INT4 (3.88× smaller). The hybrid therefore uses about 1.71× the INT4 storage while reducing this two-token routed-batch error.

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52288489981

This is now a real per-token router/dispatch comparison, but inputs are still synthetic and only one MoE layer and two tokens are executed. It does not establish end-to-end model accuracy or full transformer inference.

### Model-produced Qwen3 layer-0 activation

`checkpoint_qwen3_layer0_forward.py` now creates the router input from a real checkpoint token rather than a synthetic vector. It range-fetches only the configured BOS embedding row (token ID `151643`), then executes the layer-0 operations on CPU using the real BF16 checkpoint matrices converted to FP32:

1. Input RMSNorm.
2. Q/K/V projections and per-head Q/K RMSNorm.
3. Position-zero rotary embedding (identity at position 0) and single-token grouped-query attention.
4. Output projection and attention residual.
5. Post-attention RMSNorm to produce the actual MoE router input.
6. Real layer-0 router, selected top-8 expert matrices, and their routed SwiGLU expert outputs.

Actual selected experts were `[84, 1, 53, 119, 68, 114, 16, 5]`. The runner read 108.51 MiB of selected tensors, including one 4 KiB embedding row; it did not download the embedding matrix or full model.

Against the same selected-expert BF16 reference, the rank-32 expert-local lattice + INT4 residual achieved 7.07% MoE-output relative L2 error, versus 9.12% for signed INT4. Including the attention residual, the decoder-block output errors were 5.14% for the hybrid and 6.63% for INT4. The hybrid working set for the eight selected experts was 33,226,752 bytes (2.27× smaller than BF16); INT4 used 19,464,192 bytes (3.88× smaller).

Validation workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52290117720

Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52290117720/artifacts/18048680450

The reference uses one BOS token at position zero and one decoder layer. Because there is only one causal key, the attention softmax is exactly one; this is a valid single-position attention case but does not validate multi-token attention, RoPE at non-zero positions, KV caching, prompt prefill or autoregressive generation. It is the first test in this branch where the activation is produced by checkpoint embedding and attention weights rather than supplied synthetically.

### Two-token sequential decode with RoPE and a real KV cache

`checkpoint_qwen3_two_token_decode.py` uses the pinned checkpoint's own `tokenizer.json` to form the two-token prompt `[151643, 9707]` (`BOS`, `Hello`). It then runs the first layer sequentially, appending each token's rotated K/V tensors before processing the next token:

- Position 0: append the first K/V pair; the cache length is 1 and each query head attends to one visible key.
- Position 1: apply non-zero RoPE, append the second K/V pair; the cache length becomes 2 and each query head attends to both visible keys.
- The reference uses 32 query heads, 4 KV heads, 128 dimensions per head and the checkpoint's `rope_theta=10,000,000`. The attention probability tensors have shapes `[32, 1]` and `[32, 2]` respectively.
- The final two-token K/V cache is 8,192 bytes in the FP32 CPU reference, equivalent to 4,096 bytes in BF16 for this single layer.

The real router independently selected `[84, 1, 53, 119, 68, 114, 16, 5]` for BOS and `[62, 87, 75, 6, 47, 36, 21, 122]` for `Hello`, giving a 16-expert union. The runner fetched 189,284,864 bytes (180.52 MiB) of checkpoint tensor payload plus the 11.42 MB tokenizer JSON. It did not fetch the complete embedding matrix or the full checkpoint.

| Two-token routed output | Signed INT4 relative L2 | Rank-32 hybrid relative L2 |
|---|---:|---:|
| MoE output, aggregate | 8.79% | **6.97%** |
| Decoder-block output, aggregate | 5.44% | **4.31%** |

The hybrid improved both tokens individually:

| Position | Token | MoE INT4 | MoE hybrid | Block INT4 | Block hybrid |
|---:|---|---:|---:|---:|---:|
| 0 | BOS | 9.12% | **7.07%** | 6.63% | **5.14%** |
| 1 | Hello | 8.18% | **6.80%** | 4.15% | **3.45%** |

The 16-expert projection working set is 150,994,944 bytes in BF16, 38,928,384 bytes in INT4 (3.88× smaller), and 66,453,504 bytes in the rank-32 hybrid (2.27× smaller). The hybrid uses about 1.71× the INT4 storage for lower measured error on both routed tokens.

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52292025489

Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52292025489/artifacts/18049450453

All 10 workflow jobs passed, including the 40 existing MatrixFlow MoE regressions.

**Scope:** this is a two-token, sequential forward through layer 0 using real checkpoint embeddings, attention and expert weights. Both input tokens are supplied in advance; this is not autoregressive token generation, a long prompt, full 48-layer inference, or a production KV backend. The CPU reference keeps K/V in FP32 and separately reports the BF16 cache budget. This validates cache append and causal attention at positions 0 and 1, not page eviction, long-context paging or cache quantization.

`checkpoint_matrixflow_fp4_lattice_smoke.py` compares the existing MatrixFlow signed-INT4 and 5D shared-expert lattice implementations with the actual selected Qwen3 weights for this one sparse layer. It measures gate, up and down projections and the complete routed expert block.

On this fixed route, signed INT4 stored the three projection banks in 19,464,192 bytes versus 75,497,472 bytes for BF16 (3.88× smaller). The combined output had 9.54% relative L2 error and 0.99549 cosine similarity.

The rank-8 shared-basis lattice base stored only 724,992 bytes (104.14× smaller than BF16), but its combined relative L2 error was 99.54% and cosine similarity 0.65178. This is an unusably inaccurate configuration despite its compression ratio.

The existing quality/storage selector was run separately and selected `int4_fallback` for gate, up and down. Thus the candidate was rejected automatically, and the selected output matched the signed-INT4 baseline. Full results and commands are in `QWEN3_MATRIXFLOW_INT4_LATTICE_RESULTS.md`.

The result rejects this shared-basis rank-8 geometry for these pretrained weights, not the broader MatrixFlow approach. The next lattice experiment needs a different multidimensional structure—such as expert-local bases or limited sharing between similar experts, plus local nonlinear interactions and selectively placed residuals.

## 17-token Qwen3 KV page-boundary prefill

checkpoint_qwen3_kv_page_boundary.py extends the model-produced layer-0 attention path to a 17-token prompt. The pinned Qwen3 tokenizer supplies exactly 16 text tokens; BOS is prepended to make 17 total. The runner uses the real checkpoint embedding rows and layer-0 Q/K/V/O, Q/K normalization, RoPE, causal GQA, residual/post-attention RMSNorm and router. It records the real top-8 route for every token, but deliberately does not download or execute expert MLP banks in this page-storage experiment.

The CPU workflow checkpoint-qwen3-17-token-kv-page-boundary passed in run [52294835233](https://github.com/pirateal/MatrixFlow/actions/runs/52294835233). The final attention probability tensor is [32, 17]; the maximum per-head probability-sum error is 2.384185791015625e-7. The 17 token routes cover 24 unique expert IDs. The runner fetched 38,298,112 bytes (36.524 MiB) across 13 tensor records in one Safetensors shard, without downloading the full embedding matrix or checkpoint.

Each token's actual post-RoPE K and V tensors were serialized as BF16 and appended to the file-backed payload cache. Token 16 completed page 0; token 17 allocated page 1. The page table is [16, 1] tokens. All 34,816 logical payload bytes were read back both token-by-token and as a contiguous sequence with exact byte equality. Two 32 KiB pages allocate 65,536 physical bytes, leaving 30,720 bytes of internal fragmentation.

Artifact: [17-token page-boundary report](https://github.com/pirateal/MatrixFlow/actions/runs/52294835233/artifacts/18049992125).

This remains a one-layer prefill reference: the 17 prompt tokens are supplied together, expert MLPs and later layers are not run, and the file-backed mmap is local temporary-file storage—not an NVMe, remote-tier, RDMA, or throughput benchmark.

## HOST-memory and filesystem spill/fetch prototype

The tiered payload backend in kv_payload_store.py adds two physical storage implementations to the page metadata allocator:

- HOST pages use bounded resident bytearrays (host/process RAM in this CPU runner).
- NVME-tier pages use fixed-slot regular-file I/O with explicit seek/write/read and fsync; this is filesystem-backed storage, not proof that the underlying device is an NVMe SSD.
- TieredPagedKVPayloadCache.spill_page() copies a full page to the file tier, flushes it, updates allocator placement, then releases the host-memory copy. fetch_page() performs the reverse transfer.
- If the HOST page budget is exhausted, new pages can be allocated directly in the file tier. Both tiers support token/sequence reads, page reference sharing, prefix fork, copy-on-write and release.
- Transfer capacity is checked before placement changes; tests cover spill/fetch integrity, allocation fallback, exhausted destination capacity and shared-page reads after a spill.

The 17-token Qwen3 layer-0 prefill now validates the complete transfer path using real checkpoint-produced BF16 K/V payloads. It spills the first full 32 KiB page to a runner filesystem file, reads the complete 17-token sequence while that page is file-backed, fetches the page back to host RAM and reads the sequence again. Both mixed-tier and restored reads are byte-exact.

Workflow run: [52296610611](https://github.com/pirateal/MatrixFlow/actions/runs/52296610611)

Artifact: [17-token KV spill/fetch report](https://github.com/pirateal/MatrixFlow/actions/runs/52296610611/artifacts/18050487884)

The runner recorded one HOST-to-file transfer and one file-to-HOST transfer, 32,768 payload bytes each way, and one fsync for the spill. File read accounting was 65,536 bytes: one 32 KiB page read during mixed-tier sequence retrieval and one 32 KiB read to fetch the page back. The page's initial zero-fill is accounted separately. The file was a temporary runner filesystem file and was deleted after the test.

**Boundary:** this proves real byte movement through process memory and filesystem file I/O, not physical NVMe identification, device-level latency, sustained throughput, durable storage, direct I/O, or remote-tier transfer. Host DRAM is the same CPU memory domain in this runner; LOCAL/REMOTE payload backends and DMA/CXL/RDMA remain unimplemented.

## GitHub runner storage-device identification

kv_storage_device_probe.py inspects the mount containing the requested directory with findmnt and follows its visible block-device chain with lsblk. It then writes a 16 MiB temporary file, fsyncs it, reads it back and verifies SHA-256.

On the GitHub-hosted runner in workflow run 52297452795, the path resolved to an ext4 filesystem mounted from /dev/sda1, with parent /dev/sda reported by lsblk as model Virtual Disk, rotational=true, and no NVMe transport. The report therefore sets physical_nvme_verified=false. It does not infer the backing hardware hidden behind the virtual disk.

The byte-verified 16 MiB file probe reported approximately 1,069.7 MiB/s write and 1,180.8 MiB/s read, with an fsync call around 5.2 ms. These are short buffered filesystem measurements; reads may be served from the OS page cache. They are not physical disk throughput, direct-I/O, latency-under-load or NVMe performance measurements.

Workflow: [52297452795](https://github.com/pirateal/MatrixFlow/actions/runs/52297452795)

Combined K/V and storage-probe artifact: [report bundle](https://github.com/pirateal/MatrixFlow/actions/runs/52297452795/artifacts/18051910475)

The probe reports physical NVMe only if the visible device chain contains an NVMe disk or NVMe transport. On this runner it correctly remained unverified.

## Current limitations

- This remains a control/memory architecture reference, not a complete model runtime.
- The KV runtime has bounded memory pages and a filesystem file-I/O tier. A real 17-token Qwen3 run spills and fetches a K/V page with byte-exact reads across tiers. This is not a verified physical NVMe benchmark; LOCAL/REMOTE payloads, device-level I/O measurements, DMA/CXL/RDMA, automatic eviction/replacement policies, long-context paging and KV compression/quantization remain unimplemented.
- Real checkpoint weights have now been executed with synthetic activations and model-produced token activations. The two-token path includes sequential layer-0 attention, non-zero RoPE, actual routing and selected MoE experts. The 17-token prefill path executes layer-0 attention and top-8 routing across a page boundary, but not the expert MLPs. Later transformer layers and autoregressive generation are not executed.
- Shared-basis and expert-local rank-8/16 lattice bases are rejected for accuracy. The expert-local rank-32 lattice + INT4 residual has passed the quality selector and beaten INT4 on two dynamic synthetic routes, one BOS activation, and both tokens in a real-tokenizer two-token sequential layer-0 pass. Evidence remains limited to layer 0 and this very short input.
- Tool calls use a generic JSON event; actual model templates and constrained decoding must be added per checkpoint.
- No model is fully generated end-to-end by this branch yet.
- No CPU-free hardware execution or speedup is claimed.

## Next gates

1. Carry model-produced activations through consecutive transformer layers and compare INT4 against the rank-32 hybrid on additional layers and dynamic routes.
2. Measure expert-union residency, cache hit rates, weight-transfer costs and per-token latency on the CPU runner; keep INT4 as fallback.
3. Run the storage probe on a host with a confirmed NVMe block device. Add explicit direct-I/O and queue-depth experiments, with warm/cold cache separation and repeated runs, before making device-throughput claims.
4. Connect the MoE router/dispatch and KV page table to a common execution plan and the MHRF worker fabric.
5. Integrate the allowlisted tool broker with a checkpoint-specific generation adapter and test tool-call/resume against real model output.
6. Only then design the hardware-facing interface for router, page-table, expert-cache and tool-event controllers.

## Engineering boundary

GitHub Actions is used as a CPU simulation and verification platform. It is not
the final inference processor. Large model payloads are not downloaded in the
default workflow; optional checkpoint jobs must be separately enabled.

## Full-model CPU token-speed baseline

`token_speed_benchmark.py` adds the first actual autoregressive token-speed measurement alongside the existing 30B-A3B layer-0 and KV-page experiments. It runs the dense `Qwen/Qwen3-0.6B` checkpoint end-to-end on CPU, with the checkpoint revision resolved from Hugging Face and checked against the expected `c1899de` prefix.

The benchmark uses a fixed technical prompt, the model's chat template with thinking disabled, greedy next-token selection, and the model's own `past_key_values` cache. After one untimed warm-up it performs two measured generations of up to 24 tokens. It reports:

- prompt prefill tokens/second;
- decode tokens/second, counting only autoregressive decode forward calls after the first token;
- decode milliseconds per token;
- time to first token (model prefill time after tokenization);
- end-to-end generated tokens/second, including prompt prefill;
- model download time, model load time, CPU thread count and peak process RSS.

Workflow: the `checkpoint-qwen3-small-cpu-token-speed` job in `matrixflow-moe-runtime-kv-tool-v1.yml`. Artifact: `matrixflow-qwen3-small-cpu-token-speed`.

**Interpretation boundary:** this is a real full-model CPU autoregressive baseline, but it uses the dense 0.6B Qwen3 model so that the complete model fits a hosted CPU runner. It is not a speed result for Qwen3-30B-A3B, not a MatrixFlow-kernel speedup, and not yet a distributed multi-worker benchmark. The existing 30B-A3B experiments remain the separate sparse-layer, routing, quantization and KV architecture validation. The next comparison should use identical prompts and generated-token counts across the PyTorch baseline and a MatrixFlow execution path, with the same runner and thread settings.

### First measured hosted-CPU result (2026-12-28)

The first full-model autoregressive run completed on a GitHub-hosted Linux runner:

| Metric | Median result |
|---|---:|
| Model | Qwen3-0.6B, pinned revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Runtime | PyTorch CPU, FP32, 4 threads |
| Prompt | 32 tokens |
| Generated output | 24 tokens per run |
| Prefill throughput | 87.31 tokens/s |
| Decode throughput | **11.73 tokens/s** |
| Decode latency | 85.27 ms/token |
| Time to first token | 366.51 ms |
| End-to-end generated throughput | 10.31 tokens/s |
| Peak process RSS | 4,886.6 MiB |
| Checkpoint snapshot | 1,519,182,365 bytes |

Two measured runs produced 11.761 and 11.694 decode tokens/s. Both generated the same token sequence. The benchmark used full-model forward passes and autoregressive feedback with `past_key_values` reuse.

Artifact: [workflow run #52298847067](https://github.com/pirateal/MatrixFlow/actions/runs/52298847067) — artifact `matrixflow-qwen3-small-cpu-token-speed`.

**Baseline only:** this is dense Qwen3-0.6B PyTorch CPU inference, not MatrixFlow acceleration and not the 30B-A3B MoE target. It ran on a 4-logical-CPU hosted VM, not the user's i5-10400 PC. Treat the numbers as a reproducible reference point, not a universal CPU speed.

## Q4 dense versus Q4 MoE CPU token-speed experiment

A second generation benchmark now uses llama.cpp's CPU backend to compare two Q4_K_M GGUF models under the same runner, 4-thread setting, user prompt, greedy decoding and requested output length:

1. Dense: `NANI-Nithin/Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q4_K_M.gguf` (approximately 0.48 GB).
2. MoE: `cApMaN1987/Qwen1.5-MoE-A2.7B-Q4_K_M-GGUF`, `qwen1.5-moe-a2.7b-q4_k_m.gguf` (approximately 8.84 GB; 14.3B total / 2.7B active parameters).

The dedicated `checkpoint-q4-dense-vs-moe-cpu-token-speed` job builds llama.cpp for CPU, resolves immutable Hugging Face revisions, downloads both GGUF files, starts one local inference server at a time, warms up, and performs two measured 24-token autoregressive generations. Initial runs exposed two stale GGUF repository/file references (HTTP 404). The dense source is now `NANI-Nithin/Qwen3-0.6B-GGUF`; the MoE source is `cApMaN1987/Qwen1.5-MoE-A2.7B-Q4_K_M-GGUF`. Both must be verified by the next successful download and inference run. No Q4 throughput result is claimed until the corrected run completes. It records model revisions and file sizes, prefill tok/s, decode tok/s, decode ms/token, prompt/generated token counts, server startup time and per-run llama.cpp timings.

This is a more apples-to-apples comparison between Q4 dense and Q4 MoE because both use the same inference engine and CPU backend. Compare these two results directly. The earlier Transformers FP32 Qwen3-0.6B 11.73 tok/s result is a separate runtime baseline and must not be treated as a controlled Q4 speed comparison.

The MoE test is deliberately Qwen1.5-MoE-A2.7B rather than Qwen3-30B-A3B Q4: the latter's Q4_K_M file is approximately 18.56 GB and is too large for a sensible first hosted-runner experiment. No MatrixFlow custom kernels are used in this benchmark; it measures the standard llama.cpp CPU reference.


## Q4 CPU generation results and expanded model matrix

### First completed dense-versus-MoE measurement

The first Q4 run successfully downloaded both checkpoints, loaded them with
llama.cpp's CPU backend, and completed warm-up plus two measured autoregressive
generations. The workflow was initially marked failed by a post-run assertion
that compared the MoE filename case-sensitively; the filename itself was valid.
The validator was corrected to compare the suffix case-insensitively.

Measured on the same four-thread GitHub-hosted CPU runner, with Q4_K_M weights,
the same technical prompt, greedy decoding, and 24 requested generated tokens:

| Model | Architecture | Total / active parameters | Approx. GGUF size | Median prefill | Median decode | Decode latency |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Dense | 0.6B / 0.6B | 0.48 GB | 233.2 tok/s | **78.64 tok/s** | 12.72 ms/token |
| Qwen1.5-MoE-A2.7B | MoE | 14.3B / 2.7B | 9.5 GB | 34.9 tok/s | **19.17 tok/s** | 52.17 ms/token |

The dense model decoded about 4.1 times as fast in this run. This is an
important counterexample to assuming that active parameter count alone predicts
CPU generation speed. MoE routing, expert-weight working-set size, memory
bandwidth, cache misses and the cost of touching selected expert banks can
outweigh the reduced arithmetic. The result is specific to this model pair,
quantization, llama.cpp build, and hosted runner; it is not a universal rule
that dense models always beat MoE.

**Measurement boundary:** the benchmark uses standard llama.cpp CPU inference,
not MatrixFlow custom kernels. It reports server timings for actual token
generation. The hosted runner is not the user's i5-10400 machine, and the
result should not be compared directly with the separate PyTorch FP32 result.
The two measured repeats are useful initial evidence, not a large statistical
sample. The final workflow now also checks that both measured repeats produced
valid timings and preserves the raw timing objects in the JSON artifact.

### Expanded six-model Q4_K_M experiment

The next benchmark keeps the same engine, thread count, prompt, greedy decode
settings and requested output length while testing six model variants:

| Model | Family / architecture | Approx. Q4_K_M file size | Why include it |
|---|---|---:|---|
| Qwen3-0.6B | Dense | 0.48 GB | Existing fast baseline |
| Qwen3-1.7B | Dense | 1.28 GB | Same family at a larger parameter scale |
| Llama 3.2 1B Instruct | Dense | 0.81 GB | Different tokenizer/model family |
| Gemma 3 1B IT | Dense | 0.81 GB | Small alternative architecture |
| Phi-4-mini Instruct | Dense, 3.8B class | 2.49 GB | Larger compact model |
| Qwen1.5-MoE-A2.7B | MoE | 9.5 GB | Large total weights with sparse activation |

GGUF repositories and filenames are pinned to immutable Hugging Face revisions
at run time. The source model cards list the selected Q4_K_M files and sizes:
Qwen3-1.7B, Llama 3.2 1B Instruct, Gemma 3 1B IT, Phi-4-mini Instruct, and
Qwen1.5-MoE-A2.7B. The MoE file is from the corrected repository used by the
successful inference test. Model sources are candidates until the expanded
workflow has downloaded and run each one successfully.

The benchmark downloads and tests one checkpoint at a time, using an isolated
temporary Hugging Face cache that is removed after each model. This prevents
the large MoE checkpoint and the smaller models from accumulating on the
runner's disk. Each model receives one warm-up and two measured generations.
The artifact records immutable revisions, exact downloaded byte counts, prompt
and generated token counts, prefill/decode throughput, decode latency, server
startup time and raw llama.cpp timing data.

The model chat wrappers differ by family (Qwen, Llama, Gemma and Phi). The
benchmark applies the appropriate plain-text instruction wrapper for each
checkpoint. The prompt body and decoding settings are held constant. Because
tokenizers differ, prompt token counts may differ; report those counts rather
than assuming identical tokenization.

### What this experiment should tell us

1. Whether Qwen3-0.6B's high decode rate is mainly a small-model advantage or
   a family-specific implementation advantage.
2. How decode throughput scales from 0.6B to 1.7B and 3.8B dense models.
3. Whether different 1B-class architectures have materially different CPU
   throughput at similar Q4 file sizes.
4. Whether MoE remains slower when compared with several dense models rather
   than only one small dense baseline.
5. Which model sizes offer a useful balance between generation speed and
   capability for CPU-only worker nodes.

Do not select a production model on tok/s alone. The next stage should add a
small fixed quality/task check (instruction following, structured JSON/tool
call, and a short reasoning task) and repeat measurements on a known physical
CPU host. For MatrixFlow, the most valuable follow-on instrumentation is
per-layer timing, expert selection and residency, cache-miss/memory-bandwidth
counters where available, and bytes moved per generated token. That can reveal
whether a MatrixFlow expert layout or cache-resident execution plan improves
the MoE bottleneck rather than merely comparing model sizes.

### Completed six-model measurements

Workflow run [#267](https://github.com/pirateal/MatrixFlow/actions/runs/52306189375)
completed successfully. All six Q4_K_M files were downloaded and executed by
llama.cpp on the same four-logical-CPU Linux runner. The benchmark used four
threads, greedy autoregressive decoding, one warm-up and two measured runs of
24 generated tokens per model.

| Model | Architecture | Parameters (total / active) | GGUF bytes | Median prefill | Median decode | Decode latency |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Dense | 0.6B / 0.6B | 484,220,416 | 202.53 tok/s | **74.99 tok/s** | 13.34 ms/token |
| Llama 3.2 1B Instruct | Dense | 1.0B / 1.0B | 807,694,464 | 88.08 tok/s | **43.00 tok/s** | 23.26 ms/token |
| Qwen3-1.7B | Dense | 1.7B / 1.7B | 1,282,439,584 | 66.00 tok/s | **30.38 tok/s** | 32.92 ms/token |
| Gemma 3 1B IT | Dense | 1.0B / 1.0B | 806,058,496 | 75.36 tok/s | **32.85 tok/s** | 30.45 ms/token |
| Qwen1.5-MoE-A2.7B | MoE | 14.3B / 2.7B | 9,496,237,344 | 27.65 tok/s | **17.53 tok/s** | 57.03 ms/token |
| Phi-4-mini Instruct | Dense | 3.8B / 3.8B | 2,491,874,688 | 24.96 tok/s | **13.46 tok/s** | 74.29 ms/token |

The best decode rate in this six-model set was Qwen3-0.6B at 74.99 tok/s.
Llama 3.2 1B reached 43.00 tok/s, while the other 1B-class dense model,
Gemma 3 1B, reached 32.85 tok/s. Qwen3-1.7B reached 30.38 tok/s. Phi-4-mini
was the slowest dense model at 13.46 tok/s. The 14.3B-total / 2.7B-active
MoE model reached 17.53 tok/s: slower than the 1.7B Qwen3 and both 1B-class
dense models, but faster than Phi-4-mini in this particular run.

The result reinforces that active parameter count alone does not determine
CPU decode speed. Expert-bank working-set size, routing, memory bandwidth,
cache behaviour, model architecture and implementation all matter. The
difference between Llama 3.2 1B and Gemma 3 1B also shows that similar
parameter counts and file sizes do not guarantee equal throughput.

**Measurement limits:** two measured repeats per model are an initial
comparison, not a high-confidence statistical characterization. Prompt token
counts vary by tokenizer. These are llama.cpp Q4_K_M CPU results, not
MatrixFlow-kernel results, and the four-logical-CPU hosted VM is not the
user's i5-10400 or a physical multi-socket server. Do not compare these
numbers directly with the separate PyTorch FP32 benchmark.

Artifact: [six-model raw JSON report](https://github.com/pirateal/MatrixFlow/actions/runs/52306189375/artifacts/18054342697).

### Engineering implications and next measurements

1. Keep Qwen3-0.6B as a fast dense smoke-test model and Llama 3.2 1B as a
   second small dense candidate. Model quality and task suitability still need
   a separate fixed evaluation before selecting a default.
2. Treat Qwen1.5-MoE-A2.7B as a useful CPU MoE stress target, not as evidence
   that sparse activation automatically makes CPU inference faster.
3. Profile the MoE decode path by layer and expert: record selected expert IDs,
   expert-weight bytes touched, resident-bank hits/misses, time waiting on
   memory, and per-token latency. This is the evidence needed to target
   MatrixFlow's expert-local lattice and cache-resident layouts.
4. Run the same benchmark on a known physical CPU host, then compare
   single-worker and multi-worker inference with communication costs included.
   Keep model, quantization, prompt, output length and runtime build fixed.
5. Add a modest task-quality gate (instruction following, structured output
   and a short reasoning task) before treating raw tok/s as a model-selection
   result.

The expanded job is
`checkpoint-q4-dense-vs-moe-cpu-token-speed` in
`.github/workflows/matrixflow-moe-runtime-kv-tool-v1.yml`. It tests six
models with two measured repeats each and a 90-minute job limit.


## Router-driven expert residency experiment

The new `checkpoint-expert-residency-simulation` job adds a bounded,
trace-driven first measurement for the Qwen3-30B-A3B layer-0 expert bank.
It downloads the real router tensor only, applies it to 32 deterministic
synthetic activation vectors, and records the actual top-8 expert IDs selected
by that checkpoint router. The activation vectors are synthetic; they are not
hidden states produced by a full transformer.

The simulator replays those 256 expert accesses through independent LRU
residency models with capacities of 1, 2, 4, 8 and 16 complete expert payloads.
For Qwen3-30B-A3B, each expert has gate, up and down BF16 matrices with a
combined payload of 9 MiB per layer. The report records hits, misses,
evictions, hit rate and modelled payload bytes fetched from a backing tier.
No expert MLP weights are downloaded or executed in this stage.

**Interpretation boundary:** these capacities are software residency-tier
sizes, not claims about a CPU's L2/L3 cache. Modelled payload bytes are not
measured DRAM traffic, and the result does not establish a token-speed
improvement. The next gate is to feed longer routes from model-produced
activations into the same simulator, then measure real expert dispatch and
memory behaviour on a known CPU host with hardware counters where available.
Only after that should the residency policy be compared by end-to-end
generated tokens/second.

Workflow: `checkpoint-expert-residency-simulation` in
`.github/workflows/matrixflow-moe-runtime-kv-tool-v1.yml`.

Artifact: `matrixflow-qwen3-expert-residency-report`.
