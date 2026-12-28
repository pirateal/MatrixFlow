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

Latest complete workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52283748239 (seven jobs passed, including real top-8 sparse-layer execution).

The expert smoke uses a deterministic synthetic input vector and real checkpoint weights. It is a real single-expert compute test, not a full transformer forward pass or a performance benchmark.

## Current limitations

- This remains a control/memory architecture reference, not a complete model runtime.
- The KV manager accounts page placement; it does not yet store KV tensor payloads or implement real DMA, CXL, RDMA, NVMe I/O, compression or eviction.
- The expert smoke loads one selected expert's real tensors. A reusable expert cache/loader, router-driven top-k execution across all selected experts, and multi-layer generation are not implemented yet.
- Router tests in the general runtime still use synthetic logits; model-specific router integration is the next gate.
- Tool calls use a generic JSON event; actual model templates and constrained decoding must be added per checkpoint.
- No model is fully generated end-to-end by this branch yet.
- No CPU-free hardware execution or speedup is claimed.

## Next gates

1. Execute a real Qwen3 layer-0 router with a deterministic activation, select top-8 experts, fetch only those expert tensors, and combine their weighted outputs.
2. Connect the real router and expert path to MatrixFlow FP4/lattice tiles, with explicit reconstruction-error and output-equivalence measurements.
3. Add a real paged KV payload backend with bounded memory and file-backed tests.
4. Connect the MoE router/dispatch and KV page table to a common execution plan.
5. Integrate the allowlisted tool broker with a checkpoint-specific generation adapter and test tool-call/resume against real model output.
6. Only then design the hardware-facing interface for router, page-table, expert-cache and tool-event controllers.

## Engineering boundary

GitHub Actions is used as a CPU simulation and verification platform. It is not
the final inference processor. Large model payloads are not downloaded in the
default workflow; optional checkpoint jobs must be separately enabled.
