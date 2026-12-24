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
- Two portable PyTorch reference variants: tile-streamed and groupwise execution.
  Neither path materializes a full FP32 copy of the matrix; both temporarily decode
  quantized values for arithmetic.
- A first CuPy RawKernel CUDA GEMV backend in `matrixflow_int4_cuda.py`. One warp
  computes one output row, decodes packed nibbles in registers, applies FP16
  row/group scales, and accumulates directly in FP32. It consumes the packed
  representation without a full dequantization buffer.
- CUDA-only correctness tests and an OLMoE-shaped / real-checkpoint benchmark
  harness, including both CUDA-event and synchronized wall-clock timing.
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
2. The portable PyTorch path still decodes groups before arithmetic. The new CUDA
   RawKernel is a first single-token GEMV prototype, not a tuned production kernel;
   it has not yet been executed on the target RTX 3060 in this development session.
3. The CUDA path supports single-vector GEMV only. There is no prompt-prefill GEMM,
   batch GEMM, fused gate/up/SiLU/down kernel, router, or expert dispatch yet.
4. The first benchmark compares the packed CUDA path with PyTorch FP16 linear.
   It is not a comparison against a production Q4_K_M GGUF runtime.
5. Attention, router, normalization, residuals, tokenizer and sampling are not
   included.
6. Tucker/factorized execution, collision-free MACP physical allocation, expert
   scheduling, prefill batching and KV-cache acceleration remain later milestones.

## Next engineering gate

Do not proceed to a full model adapter until the tests pass on CPU; one real expert
loads from the checkpoint; packed storage counts all scale metadata; numerical error
is recorded for gate, up, down and the complete expert; CPU and CUDA timing is
measured with synchronization; and MatrixDSP/PyTorch results are compared without
host/device conversion time inside kernel timing.

## First native CUDA kernel prototype

The new `matrixflow_int4_cuda.py` module uses CuPy `RawKernel` and DLPack
zero-copy tensor views to run a CUDA kernel over the existing packed layout.
It is intentionally limited to one input vector (single-token GEMV) so we can
validate the data path before attempting a more complex prefill kernel.

Run CUDA correctness tests from the experiment directory:

    python -m unittest -v test_matrixflow_int4_cuda.py

Run a synthetic benchmark with OLMoE projection dimensions (no model download):

    python experiments/moe_expert_v1/benchmark_cuda_gemv.py --smoke

From Windows File Explorer, run `run_cuda_kernel_smoke.bat`.

Run against one real expert after installing `safetensors` and
`huggingface_hub`:

    python experiments/moe_expert_v1/benchmark_cuda_gemv.py --hf-repo allenai/OLMoE-1B-7B-0125-Instruct --layer 0 --expert 0 --output experiments/moe_expert_v1/cuda_kernel_report.json

The benchmark reports, per projection, packed-storage ratio, output error versus
the PyTorch packed reference, output error versus dense FP16, CUDA-event time,
and synchronized wall time. It also measures the complete gate/up/SiLU/down
single-expert path. The synchronized wall time is important because a small GEMV
may be limited by launch and Python/DLPack overhead even when the GPU kernel
itself is fast.

The CUDA kernel's expected data path is:

1. Warp selects an output row.
2. Each lane reads adjacent packed bytes from that row.
3. Both signed nibbles are sign-extended in registers.
4. Each pair is multiplied by its two activation values.
5. A warp reduction produces the current group's partial dot product.
6. Lane zero applies that row/group scale and adds to the FP32 output accumulator.
7. The completed row is written once.

The CUDA tests and benchmark are committed source, not measured results. They
must be run on the target CUDA machine; this development session did not have
the RTX 3060 available to compile or execute the RawKernel. Do not treat a
successful Python import or a synthetic CPU test as a CUDA kernel validation.


## New research: 4D Cross-Lattice Neural Computation

The experiment now includes a second compute path beyond packed INT4:
MatrixFlow Cross-Lattice Projection (MCLP). It views a projection as a 4D
lattice of output cells, input cells, local output coordinates and local input
coordinates. It shares input/output bases across lattice axes and uses one
small interaction core per cell. An optional packed INT4 residual stores the
information that the shared bases do not capture.

See TENSOR_LATTICE_DESIGN.md for the equations, nonlinear cell-gated neural
layer, parameter counts, limitations and research gates.

CPU-first entry points:

    python -m unittest -v experiments.moe_expert_v1.test_matrixflow_tensor_lattice experiments.moe_expert_v1.test_matrixflow_neural_lattice
    python experiments/moe_expert_v1/benchmark_tensor_lattice.py --smoke

On Windows, run run_tensor_lattice_cpu.bat. The synthetic smoke benchmark uses
1024x2048 OLMoE-shaped gate/up matrices, plus an unstructured random control.
It selects shared-lattice-only, lattice-plus-residual or plain-INT4 fallback
based on measured error and storage.

The current CPU tests validate the math and trainable layer gradients; the
synthetic benchmark is not a measurement of pretrained OLMoE weights. The
unfused CPU reference is not faster than dense BLAS. The next decisive step is
to run the optional real-checkpoint CPU test, collect representative hidden
states, then build a fused GPU contraction kernel.


The new trainable nonlinear layer also has a teacher/student optimisation demo:

    python experiments/moe_expert_v1/train_tensor_lattice_demo.py --steps 300 --samples 256

A CPU run reduced the toy teacher/student MSE from about 0.1536 to 0.000142
in 300 steps. This checks trainability only; it is not an LLM quality test.


## New research: five-dimensional shared-expert lattice for MoE

MCLP is now extended across the expert dimension. The five axes are:

    [expert, output_cell, input_cell, local_output, local_input]

Each output/input basis is shared across the expert bank, while each expert
keeps its own small coupling cores. For gate and up projections, the same
token input can be projected into shared input-lattice coordinates once and
reused across the selected top-k experts. The down projection receives a
different intermediate activation for each expert, so its input latents must
be calculated per selected expert.

New files:

- matrixflow_moe_lattice.py: CPU bank decomposition, adaptive base-only /
  lattice-plus-INT4-residual / plain-INT4 selection, selected-expert execution
  and router-weighted aggregation.
- matrixflow_neural_moe.py: trainable shared-basis expert banks with optional
  nonlinear cell gates and a complete gate/up/down MoE block.
- test_matrixflow_moe_lattice.py and test_matrixflow_neural_moe.py: CPU
  decomposition, routing, aggregation, parameter-count and gradient tests.
- benchmark_moe_lattice.py: shared-basis synthetic expert bank versus random
  unstructured control, plus an operation-count model.
- TENSOR_LATTICE_MOE_DESIGN.md: 5D equations, dataflow, limits, CPU results,
  theoretical hardware cost model and next experiments.
- moe_lattice_cpu_report.json: recorded CPU measurements and caveats.

Run from the repository root:

    python -m unittest -v experiments.moe_expert_v1.test_matrixflow_moe_lattice experiments.moe_expert_v1.test_matrixflow_neural_moe
    python experiments/moe_expert_v1/benchmark_moe_lattice.py

In the 8-expert synthetic control, the hybrid shared lattice plus INT4
residual reached about 0.0060 weight relative-L2 error versus about 0.1041
for plain INT4, using 3.58x less storage than dense FP16. The random control
rejected the lattice and chose plain INT4. These are synthetic mechanism tests,
not pretrained OLMoE measurements. The CPU reference is slower than dense
BLAS; do not interpret it as a CPU speedup.

For the 64-expert OLMoE-shaped parameterisation, one trainable linear bank
uses about 1.204M parameters versus 134.218M dense parameters (111.46x fewer).
A base-only MAC count suggests 78.77x fewer multiply-accumulates for top-8
routing at the selected tile/rank sizes. This is only a theoretical count:
any dense residual correction must be added, and could erase most compute
savings. Real checkpoint and activation tests are the next gate.


### Per-token routing and real expert-bank analysis

The offline 5D reference now accepts both a single shared top-k list and a
different top-k expert list for every token in the batch. The tests cover
base-only, lattice-plus-residual and plain-INT4 fallback routing.

The real-checkpoint analyzer is now available:

    python -m pip install safetensors huggingface_hub
    python experiments/moe_expert_v1/analyze_olmoe_expert_bank.py --layer 0 --projection gate_proj

It loads all selected experts for one projection from the checkpoint index,
fetches only the safetensors shards containing those tensors, and measures
shared-basis reconstruction plus the selected adaptive storage mode. Run
gate_proj, up_proj and down_proj separately to keep peak host memory lower.
The default is all 64 experts; --experts can select a smaller prefix for a
quick preliminary run.

This first real-bank analysis reports weight-space structure only. It does not
measure router-selected activations or language-model perplexity. A good
weight reconstruction score is a necessary diagnostic, not sufficient proof
of inference quality.


The 5D weight bank also supports the sequence dimension at runtime. Activations
may be shaped [batch, sequence, hidden], with per-token expert indices shaped
[batch, sequence, top_k]. This creates a six-axis intermediate lattice message
field and allows every token to select its own experts. The CPU tests cover
that route through both the decomposed-weight reference and trainable
gate/up/down MoE block.



## Unified multidimensional compute fabric

The integration experiment combines multiscale N-D topology, bidirectional
fine/coarse feedback, event-triggered recurrent updates, shared numeric relation
transforms, top-k expert routing with low-rank expert corrections, optional
packed signed-INT4 shared weights, and a separate exact GF(16) symbol path with
reversible packed state snapshots.

The numeric path can execute all input feature cells, select them using
scalar activation-times-weight energy, use a per-feature column-energy score,
or use an interaction-aware output sketch to account for reinforcement and
cancellation. It reports selector work separately from exact cell projections,
event updates and logical state traffic.

See UNIFIED_COMPUTE_FABRIC.md for algorithm details and
MATRIXFLOW_NPU_UNIT_BLUEPRINT.md for the proposed compute-tile, memory,
interconnect and asynchronous-control organization.

Run the unified CPU tests from the experiment directory:

    python -m unittest -v test_matrixflow_unified_fabric.py

Compare event-driven updates with synchronous full-node Jacobi sweeps:

    python benchmark_unified_fabric_schedules.py --shape 4,4,4 --width 4 --levels 3

Compare interaction-aware feature-cell selection at half budget:

    python benchmark_unified_fabric_schedules.py --shape 4,4,4 --width 8 --levels 3 --tile-in 2 --cell-selector column_energy --active-fraction 0.5

The schedule benchmark reports node evaluations, selected cells,
estimated message/controller MACs, neighbour messages, logical state-payload
bytes, gate evaluations, convergence, final-state difference and wall time.
Event-driven and synchronous schedules can follow different trajectories;
work ratios must be interpreted alongside final-state error and convergence.
Logical state-payload bytes are not measured DRAM traffic.

Nonlinear expert-specific cell gates are available as an opt-in mode:

    python benchmark_unified_fabric_schedules.py --shape 4,4,4 --width 8 --levels 3 --tile-in 2 --cell-selector interaction --active-fraction 0.5 --nonlinear-cell-gates

They are disabled by default because untrained gate parameters can change
recurrent stability. Calibrate/train them and check bounded convergence before
enabling them in a workload. The Python reference is not a speed-optimized
kernel.

The numeric INT4 path packs the shared relation transforms only; expert
low-rank corrections, router, gates and node state remain FP32. GF(16) is an
exact finite-field symbol algebra, not floating-point FP4 or signed INT4.


## Calibration-aware sparse residual selection

The 5D shared-expert lattice residual planner now accepts calibration inputs
and can rank sparse signed-INT4 residual tiles using:

- coefficient energy;
- expected activation-weighted output energy;
- quantization-aware output-error reduction from storing each INT4 tile.

The planner evaluates candidate plans against both weight reconstruction
error and calibration-output error, compares against a full INT4 calibration
baseline, includes residual metadata in storage, and falls back to full INT4
when no hybrid plan satisfies the quality/storage gates.

See CALIBRATED_RESIDUAL_SELECTION.md for the equations and input contract.

Run the CPU tests:

    python -m unittest -v test_calibrated_sparse_residual.py

Compare the three selectors on a controlled synthetic expert bank:

    python benchmark_calibrated_sparse_residual.py --experts 4 --samples 64

Calibration inputs should be captured at the exact input to each expert
projection (gate, up or down), preferably from representative prompt and
sequence traffic. The included fixture is only a selector-mechanism test; it
is not a real OLMoE checkpoint evaluation. This is an offline residual-plan
decision, separate from per-token feature-cell selection and event scheduling.


## New research: Axis-Braided Tucker Feedback (ABTF)

ABTF adds a four-axis projection path with explicit cross-axis nonlinear interaction:

`W[out_cell, in_cell, out_local, in_local]`

The CPU reference fits a four-mode HOSVD/Tucker representation, contracts both
input axes into a compact latent plane, mixes the core, and expands across the
two output axes. A bounded multiplicative braid couples coarse summaries of
the input-cell and local-feature axes into the fine output lattice. An optional
relaxed recurrent state provides local feedback.

This is a research candidate, not a replacement for MCLP or the unified fabric.
The first benchmark deliberately includes both a structured tensor and a
random full-rank control so low-rank compression cannot be mistaken for a
universal property.

Run:

    python -m unittest -v test_axis_braided_lattice.py
    python benchmark_axis_braided_lattice.py --shape 16,16,8,8 --rank 4 --batch 8 --output abtf_cpu_report.json

See ABTF_CPU_REPORT.md and ABTF_CPU_REPORT.json for the measured CPU results,
limitations and next validation gates. The initial synthetic case stores 2.734%
of dense FP32 weights with 5.86% weight error and 7.40% projection error, but
the factorized NumPy projection is slower than dense NumPy and the same rank
fails on a random full-rank control. No speedup or real-model quality claim is
made.


## New research: Six-Axis Cross-Braid CP Lattice

The six-axis experiment treats a projection as
`W[output_cell_0,input_cell_0,output_cell_1,input_cell_1,output_cell_2,input_cell_2]`.
A CP decomposition contracts the three input axes into a compact latent rank vector
and expands across the three output axes without reconstructing the dense weight.
A separate nonlinear cell adds bounded cross-output interaction and recurrent
relaxation.

CPU entry points:

    python -m unittest -v test_six_axis_braid.py
    python benchmark_six_axis_braid.py --shape 8,8,6,6,4,4 --rank 3 --batch 8 --iterations 80 --output six_axis_cpu_report.json

See SIX_AXIS_CPU_REPORT.md and six_axis_cpu_report.json. The controlled CP-rank-3
synthetic tensor stores 432 bytes versus 147,456 bytes dense, with near machine
precision reconstruction. A same-rank random full-rank control has 99.665%
relative error, and the factorized NumPy projection is slower than dense NumPy
in this small test. This is evidence for structure-dependent compression, not
a general compression or speedup claim. Real expert weights and CUDA remain
unvalidated.


## Hybrid six-axis CP + sparse INT4 residual

The hybrid experiment adds a block-sparse, per-block-scaled signed-INT4 correction
to a six-axis CP base. Residual blocks are selected by magnitude and applied
directly in a grouped output/input matrix view. This tests whether broad
multilinear structure and localized exceptions can coexist in one representation.

Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_hybrid_six_axis_residual.py
    OPENBLAS_NUM_THREADS=1 python benchmark_hybrid_six_axis_residual.py --shape 8,8,6,6,4,4 --rank 2 --batch 8 --keep-fraction 0.25 --iterations 80 --output hybrid_six_axis_cpu_report.json

See HYBRID_SIX_AXIS_CPU_REPORT.md and hybrid_six_axis_cpu_report.json. The
synthetic benchmark estimates 22.26x payload reduction, but hybrid reconstruction
error remains 23.84%, projection error 25.41%, and the Python/NumPy block-loop
projection is about 9.25x slower than dense NumPy. The INT4 storage is an
estimated packed representation; Python keeps int8 arrays in memory. This is a
correctness and trade-off prototype, not a deployable compression or speed result.


## Activation-aware adaptive six-axis residual

This experiment compares residual block selection by weight magnitude with
selection by estimated activation impact. For a residual tile R and calibration
activation slice X, the activation score is ||R @ X^T||_F. Both methods use the
same block budget and per-block signed-INT4 quantization.

Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_adaptive_six_axis_residual.py
    OPENBLAS_NUM_THREADS=1 python benchmark_adaptive_six_axis_residual.py --output adaptive_cpu_report.json

See ADAPTIVE_SIX_AXIS_CPU_REPORT.md, adaptive_cpu_report.json and
adaptive_20_config_sweep.json. On the synthetic test, activation-aware selection
reduced held-out projection error from 14.29% to 10.72% at identical estimated
payload (about 24.9% relative error reduction). The 20-case sweep exposes the
storage/error trade-off across rank, block size and residual budget. These are
synthetic CPU results; activation distribution shift, real expert weights and
CUDA remain unvalidated.


## Multi-profile activation calibration under distribution shift

A follow-up stress test checks whether activation-aware residual selection overfits
one calibration distribution. It compares single-profile calibration, calibration
using concatenated samples from two opposing channel-energy profiles, and
weight-magnitude selection. Run:

    OPENBLAS_NUM_THREADS=1 python benchmark_activation_distribution_shift.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_activation_distribution_shift.py

See ACTIVATION_DISTRIBUTION_SHIFT_REPORT.md and
activation_distribution_shift.json. In the synthetic reversed-profile test,
multi-profile calibration reduces projection error from 6.84% to 4.13% versus
single-profile activation selection, while slightly sacrificing matched-profile
accuracy. This motivates robust multi-profile or worst-case calibration rather
than tuning residuals to one activation batch.


## Real MoE checkpoint inspection harness

A first real-weight validation harness now targets the public
`FlameF0X/TinyMoE-100m-2x8-retrained` Mixtral-style checkpoint. It lazily scans
safetensors expert projection tensors, maps each 2D projection into the
interleaved six-axis MatrixFlow layout, and compares dense CPU projection with
six-axis CP projection.

See `REAL_MOE_CHECKPOINT_VALIDATION.md` for checkpoint metadata, setup,
reproduction commands, and validation gates. Five shape/layout/key-parser unit tests pass.
Important: the 399 MB checkpoint could not be downloaded in the isolated
execution environment, so no actual learned-weight result is claimed yet.
The harness uses Gaussian probe inputs unless later extended with captured
expert activations; this is a projection stress test, not model-quality proof.


Safetensors ingestion has also been exercised end-to-end with a generated
Mixtral-key fixture: two experts × three projections, exact six-axis layout
round-trips, and CP analysis. Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_real_moe_checkpoint.py test_real_moe_safetensors_integration.py

These fixtures validate the reader and layout code only. The actual pretrained
399 MB checkpoint download is still blocked in the current execution runtime;
no real learned-weight metrics are claimed.


The first real TinyMoE checkpoint CPU results are documented in [REAL_TINYMOE_LAYER0_CP_RESULTS_2026-12-24.md](REAL_TINYMOE_LAYER0_CP_RESULTS_2026-12-24.md). The rank-4 six-axis CP configuration was rejected because it reconstructed real expert weights poorly despite extreme storage reduction.

The follow-up 4D MCLP results are in [REAL_TINYMOE_MCLP_RESULTS_2026-12-24.md](REAL_TINYMOE_MCLP_RESULTS_2026-12-24.md). The first 64 x 128, rank-8 configuration fell back to INT4 on these real matrices; tile/rank sweeps and shared-expert bases are the next tests.

## Adaptive Region Execution (ARE)

The next architecture layer is a region-aware compiler and heterogeneous
execution plan. Rather than choosing one representation for an entire model,
ARE profiles each neural-network region and compares dense FP16/BF16, packed
INT4, 4D MCLP, CP/six-axis, shared-expert 5D lattice, and residual hybrids.
Selection is constrained by held-out output error, complete storage, target
backend support, and measured execution cost. A known-correct fallback is
retained for every region.

The architecture and CPU-first implementation milestones are documented in
[ADAPTIVE_REGION_EXECUTION_DESIGN.md](ADAPTIVE_REGION_EXECUTION_DESIGN.md).
The immediate experiment is a per-region tournament on real gate/up/down
expert weights and representative activations. Synthetic decomposition
results are useful mechanism tests, not proof of pretrained-weight structure
or measured acceleration. The selector must account for residual correction,
factor traffic, dispatch, conversion, and fusion costs.


The latest CPU CI results and measured synthetic tournament table are recorded in [ADAPTIVE_REGION_CPU_RESULTS_2026-12-24.md](ADAPTIVE_REGION_CPU_RESULTS_2026-12-24.md). The report separates successful CPU validation from still-pending pretrained-checkpoint and CUDA evidence.

## Adaptive Region Execution CPU prototype

The first executable ARE slice compares dense FP32, genuinely nibble-packed
groupwise symmetric INT4, randomized truncated-SVD factors, and a 4D cross-lattice shared-basis (MCLP) candidate for an individual
neural-network region. Selection enforces held-out output-error and storage
budgets, then chooses the fastest eligible candidate from repeated CPU
measurements. The dense path is the exact reference and safe fallback.

Run from the repository root:

    python -m unittest -v experiments.moe_expert_v1.test_matrixflow_adaptive_region
    python experiments/moe_expert_v1/benchmark_adaptive_region.py --warmup 1 --repeats 5 --output experiments/moe_expert_v1/adaptive_region_cpu_report.json

The CPU INT4 reference stores packed nibbles but unpacks them to a temporary
FP32 matrix for NumPy multiplication on each call. The report charges the
packed representation's resident bytes and separately reports the decode
temporary; its latency is not a native INT4-kernel result. The tournament tests
batch-1 decode and larger prefill batch profiles independently, because the
best representation/kernel may differ with reuse and dispatch overhead.

The current INT4 candidate now unpacks to temporary signed-int8 lanes and performs groupwise scaled accumulation without materializing a full FP32 weight matrix. This is still a portable NumPy reference, not a native packed-nibble SIMD instruction path; its timing must be re-measured in CI. The 4D MCLP candidate uses shared row/column bases and per-cell interaction cores, and is evaluated in the same output-error/storage/latency tournament when tile geometry fits.

This is an initial candidate tournament, not yet a full graph compiler. Its
seeded synthetic tests validate selector constraints and low-rank recovery.
SVD fitting is offline and excluded from per-call timing. Real checkpoint
weights and representative activations remain the next validation gate; CPU
correctness does not establish CUDA speed.


The real eight-expert 5D shared-basis test is documented in [REAL_TINYMOE_SHARED_EXPERT_RESULTS_2026-12-24.md](REAL_TINYMOE_SHARED_EXPERT_RESULTS_2026-12-24.md). At the tested 64×128 / rank-8 configuration, all three projections rejected the shared base and selected INT4 fallback (about 3.88× smaller than FP16, with about 11.7–11.9% routed-probe error).

A follow-up now tests the *expert axis itself*: `W[e] = mean(W) + Σᵣ A[e,r]B[r]`. This asks whether the eight experts lie near a low-dimensional shared expert subspace, without imposing shared spatial row/column bases. The real-checkpoint CI workflow sweeps ranks 0, 1, 2, 4, 6 and 8 for each projection. Results will be added after the run completes.


The next representation candidate is Expert-Axis Decomposition (EAD), documented in [EXPERT_AXIS_DECOMPOSITION_DESIGN.md](EXPERT_AXIS_DECOMPOSITION_DESIGN.md). Unlike shared spatial bases, EAD models each expert as a common matrix plus a low-rank combination of shared expert-variation matrices. Its direct routed projection reuses the common/variation projections across selected experts; the design note includes storage and MAC trade-offs and the required real-activation validation gates.


The initial real-weight Expert-Axis Decomposition rank sweep is documented in [REAL_TINYMOE_EXPERT_AXIS_INITIAL_RESULTS_2026-12-24.md](REAL_TINYMOE_EXPERT_AXIS_INITIAL_RESULTS_2026-12-24.md). It found that rank 1–6 leaves substantial error across all three layer-0 projections; rank 7 is nearly exact but offers essentially no storage reduction. This rejects EAD as a standalone weight compressor at this layer.

The follow-up adds [capture_tinymoe_router_trace.py](capture_tinymoe_router_trace.py), which runs the pretrained model and records actual layer-0 MoE input activations plus router top-2 choices and weights. The expert-axis analyzer accepts this trace for activation-conditioned evaluation of w1 and w3. w2 remains a synthetic-probe case until its expert-specific gated intermediate inputs are captured separately.


The first actual-activation/router evaluation is documented in [REAL_TINYMOE_EAD_ACTIVATION_RESULTS_2026-12-24.md](REAL_TINYMOE_EAD_ACTIVATION_RESULTS_2026-12-24.md). On 165 captured layer-0 tokens, rank-2 EAD produced 2.14% routed output error for w1 and 3.96% for w3 despite roughly 77% weight reconstruction error. This is promising but not yet validated on held-out prompts; the router selected expert 7 first for all tokens in this small prompt set. The next run holds out prompts 8–11 and uses grouped dense expert GEMMs as the timing baseline.


## Activation-conditioned residual correction

`analyze_activation_residual.py` adds a low-rank residual output model on top of rank-2 expert-axis decomposition. For each expert it uses calibration activations and actual routed assignments to learn a compact map `x -> residual_output`, with a low-dimensional output basis. The ridge fit is router-weighted, so high-confidence routes contribute more strongly. The workflow fits on prompts 0–7 and evaluates on held-out prompts 8–11 for w1 and w3. It reports output error, FP16 storage, per-expert calibration coverage, and CPU reference timing. This is an offline calibrated candidate; the timing is not a fused-kernel claim.


The real held-out activation-conditioned residual experiment is documented in [REAL_TINYMOE_ACTIVATION_RESIDUAL_RESULTS_2026-12-24.md](REAL_TINYMOE_ACTIVATION_RESIDUAL_RESULTS_2026-12-24.md). With rank-2 EAD plus rank-4 per-expert activation residuals, held-out routed output error fell from 2.18% to 1.41% for w1 and from 4.06% to 2.47% for w3, at about 2.60× storage reduction versus dense FP16. This is a promising small-prompt result; router coverage is skewed and more representative calibration is required.
