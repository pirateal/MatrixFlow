# MatrixFlow MoE Expert v1 — OLMoE single-expert integration test

This experiment connects existing MatrixFlow components to one real Mixture-of-Experts
feed-forward expert. It does not rewrite existing engines.

## Reused repository foundations

- MatrixDSP/src/matrix_mac.py: CuPy matrix multiplication with optional bias.
- working-vector-chips/Matrix Vector Processor Chip.py: matrix-vector path.
- working-vector-chips/Matrix Reduction Chip.py: reduction primitive for routing.
- GPU-Accelerated 5D FP4 Matrix Storage Controller: multidimensional addressing
  and nibble-storage concept.
- Matrix Address Compression and Projection (MACP): logical-to-physical address
  mapping concept. Its current sample projection is not collision-free.
- Hierarchical Tucker research: future structured-weight execution path.

## Implemented in this prototype

- Groupwise symmetric signed INT4 quantization, representable range [-7, 7].
- Two signed 4-bit values packed into each byte.
- Per-output-row, per-input-group FP16 scale metadata.
- Two portable execution variants: tile-streamed matrix-vector/matrix multiplication,
  and groupwise execution that decodes one complete input group across all output rows.
  Neither path materializes a full FP32 copy of the matrix; both temporarily decode
  quantized values for arithmetic.
- Gate, up, SiLU, elementwise gate/up product and down projection.
- Numerical comparison against full-precision PyTorch.
- Optional invocation of the existing MatrixDSP CuPy MAC when CuPy is installed.
- Optional loading of real OLMoE expert weights from a local safetensors snapshot
  or Hugging Face Hub.

**Terminology:** this is signed INT4 quantization, not IEEE/native FP4. It is the
first packed representation experiment based on the repository's nibble-storage
work. FP4 semantics should be specified separately.

## Install

CPU reference: python -m pip install torch

Real checkpoint loading: python -m pip install safetensors huggingface_hub

Optional MatrixDSP backend: install the CuPy wheel matching the local CUDA runtime,
for example python -m pip install cupy-cuda12x.

## Deterministic smoke test

From the repository root:

    python experiments/moe_expert_v1/run_olmoe_expert.py --smoke --device cpu

For an NVIDIA GPU:

    python experiments/moe_expert_v1/run_olmoe_expert.py --smoke --device cuda

The smoke test uses small synthetic matrices. It validates the format and execution
path; it is not evidence of model-quality or speed improvements.

## Windows launchers

From File Explorer, run run_cpu_smoke.bat for the CPU path or run_gpu_smoke.bat for CUDA. Both launchers execute the synthetic test and pause so the result remains visible.

## Run against one real OLMoE expert

To download only the shard(s) containing the selected expert tensors:

    python experiments/moe_expert_v1/run_olmoe_expert.py --hf-repo allenai/OLMoE-1B-7B-0125-Instruct --layer 0 --expert 0 --device cuda

For an existing local Hugging Face snapshot:

    python experiments/moe_expert_v1/run_olmoe_expert.py --weights-dir "D:\models\OLMoE-1B-7B-0125-Instruct" --layer 0 --expert 0 --device cuda

The published Instruct checkpoint config specifies BF16 weights, hidden size 2,048,
intermediate size 1,024, 16 layers, 64 experts and top-8 routing. For layer 0,
expert 0, its gate/up/down tensors are all indexed in `model-00001-of-00003.safetensors`.
The Hugging Face downloader retrieves that entire containing shard (roughly 5 GB),
not just the selected tensors; it does not download all three model shards.

The reader expects these standard tensor names:

    model.layers.0.mlp.experts.0.gate_proj.weight
    model.layers.0.mlp.experts.0.up_proj.weight
    model.layers.0.mlp.experts.0.down_proj.weight

The script follows the checkpoint index to load only the required tensors into host
memory. A containing shard may still be several gigabytes. The full model is not
loaded into GPU memory.

## Run unit tests

From the experiment directory:

    python -m unittest -v test_matrixflow_int4.py

## Report contents

The JSON report records packed weight bytes including scale metadata, storage ratio
against FP32 source weights, reconstructed matrix error, output max-absolute error,
RMSE, relative-L2 error, cosine similarity, and median execution latency. It also
reports the existing MatrixDSP CuPy MAC when available.

## Limitations

1. This is a single-token, single-expert test, not a full OLMoE runtime.
2. The portable path decodes each tile to int8 before arithmetic. It avoids
   expanding the entire matrix, but is not yet a fused native INT4 CUDA kernel.
3. The first comparison uses FP32 source weights. Comparison against a production
   Q4_K_M GGUF runtime is a separate later benchmark.
4. Attention, router, normalization, residuals, tokenizer and sampling are not
   included.
5. Tucker/factorized execution, collision-free MACP physical allocation, expert
   scheduling, prefill batching and KV-cache acceleration remain later milestones.

## Next engineering gate

Do not proceed to a full model adapter until the tests pass on CPU; one real expert
loads from the checkpoint; packed storage counts all scale metadata; numerical error
is recorded for gate, up, down and the complete expert; CPU and CUDA timing is
measured with synchronization; and MatrixDSP/PyTorch results are compared without
host/device conversion time inside kernel timing.
