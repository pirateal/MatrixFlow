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

    python -m unittest -v experiments/moe_runtime_kv_tool/test_runtime.py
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

Latest complete workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52288489981 (eight jobs passed, including actual two-token routing with distinct top-8 expert sets).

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

`checkpoint_matrixflow_fp4_lattice_smoke.py` compares the existing MatrixFlow signed-INT4 and 5D shared-expert lattice implementations with the actual selected Qwen3 weights for this one sparse layer. It measures gate, up and down projections and the complete routed expert block.

On this fixed route, signed INT4 stored the three projection banks in 19,464,192 bytes versus 75,497,472 bytes for BF16 (3.88× smaller). The combined output had 9.54% relative L2 error and 0.99549 cosine similarity.

The rank-8 shared-basis lattice base stored only 724,992 bytes (104.14× smaller than BF16), but its combined relative L2 error was 99.54% and cosine similarity 0.65178. This is an unusably inaccurate configuration despite its compression ratio.

The existing quality/storage selector was run separately and selected `int4_fallback` for gate, up and down. Thus the candidate was rejected automatically, and the selected output matched the signed-INT4 baseline. Full results and commands are in `QWEN3_MATRIXFLOW_INT4_LATTICE_RESULTS.md`.

The result rejects this shared-basis rank-8 geometry for these pretrained weights, not the broader MatrixFlow approach. The next lattice experiment needs a different multidimensional structure—such as expert-local bases or limited sharing between similar experts, plus local nonlinear interactions and selectively placed residuals.

## Current limitations

- This remains a control/memory architecture reference, not a complete model runtime.
- The KV manager accounts page placement; it does not yet store KV tensor payloads or implement real DMA, CXL, RDMA, NVMe I/O, compression or eviction.
- Real checkpoint weights have been executed for one expert and one layer. The real router has been tested on two different synthetic activations with independently selected top-8 routes; preceding attention and transformer layers still do not produce those activations.
- Shared-basis and expert-local rank-8/16 lattice bases are rejected for accuracy. The expert-local rank-32 lattice + INT4 residual has passed the quality selector and beaten INT4 on two actual per-token routes, but the evidence is still limited to one layer and two synthetic tokens.
- Tool calls use a generic JSON event; actual model templates and constrained decoding must be added per checkpoint.
- No model is fully generated end-to-end by this branch yet.
- No CPU-free hardware execution or speedup is claimed.

## Next gates

1. Scale the dynamic-route experiment to a short multi-token batch with more distinct expert unions and measured weight-fetch/working-set costs; keep INT4 as the fallback.
2. Validate rank-32 hybrid accuracy on more layers and model-produced hidden states, not only synthetic activations.
3. Connect the model-produced activation path through attention and normalization to the real Qwen3 router, then test several consecutive layers.
4. Add a real paged KV payload backend with bounded memory and file-backed tests.
5. Connect the MoE router/dispatch and KV page table to a common execution plan and the MHRF worker fabric.
6. Integrate the allowlisted tool broker with a checkpoint-specific generation adapter and test tool-call/resume against real model output.
7. Only then design the hardware-facing interface for router, page-table, expert-cache and tool-event controllers.

## Engineering boundary

GitHub Actions is used as a CPU simulation and verification platform. It is not
the final inference processor. Large model payloads are not downloaded in the
default workflow; optional checkpoint jobs must be separately enabled.
