# MatrixFlow Cross-Lattice Neural Computation (MCLP v1)

## Research objective

Test whether a neural projection can be computed through shared multidimensional
lattice coordinates instead of treating its weight matrix as one flat 2D object.
This is an execution representation and a trainable neural architecture; it is
not merely a new file format.

The first target is the gate/up/down projection structure of a small MoE expert.
The current benchmark uses OLMoE-shaped projections (gate/up: 1024 × 2048).

## 1. Four-dimensional layout

For a weight matrix W in R^(O × I), choose output and input tile sizes To and Ti.
Define R = O / To as the number of output cells, and C = I / Ti as the number
of input cells. Each lattice cell W[r,c] is a local matrix in R^(To × Ti).

The matrix is viewed as a four-axis tensor W[r,c,a,b], where r,c select a
lattice cell and a,b select a local coordinate inside that cell.

MCLP learns one output basis per output cell, A[r] in R^(To × qo), one input
basis per input cell, B[c] in R^(qi × Ti), and one small interaction core per
lattice cell, C[r,c] in R^(qo × qi).

The approximation is:

    W[r,c] ≈ A[r] × C[r,c] × B[c]

The important structural idea is basis reuse. Every cell in row r uses the
same output basis A[r], and every cell in column c uses the same input basis
B[c]. Only the small core changes from cell to cell.

## 2. Computation without rebuilding the dense matrix

For input vector x, split it into local input cells x[c]. The forward
projection is a sequence of contractions:

    z[c] = B[c] × x[c]
    h[r] = sum over c of C[r,c] × z[c]
    y[r] = A[r] × h[r]

Concatenate all y[r] to form the output. The execution path visits the
multidimensional lattice and never needs to materialise the full approximate
weight matrix.

This yields three hardware stages:

1. Input-axis projector: reduce each input tile into a short latent state.
2. Cross-cell coupler: apply the per-cell core and accumulate along the
   input-cell axis.
3. Output-axis expander: map each output-cell latent back to local neurons.

These stages can map to separate CPU/GPU routines initially and later to a
fused CUDA kernel with shared-memory staging.

## 3. Optional nonlinear cross-cell computation

The MatrixFlowCrossLatticeLayer module is a trainable PyTorch layer. In its
linear configuration, cross-cell messages are summed directly. The optional
nonlinear configuration adds a sample-dependent gate at every lattice
crossing:

    m[r,c] = C[r,c] × z[c] + b[r,c]
    g[r,c] = sigmoid(alpha[r,c] * m[r,c] + beta[r,c])
    h[r] = sum over c of SiLU(m[r,c]) * g[r,c]
    y[r] = A[r] × h[r] + output_bias[r]

This creates a learned nonlinear interaction at every row-cell/column-cell
crossing. It is a new trainable layer, not an algebraically exact replacement
for an existing pretrained dense projection. It is a candidate for training
from scratch, adapter training, or a future MatrixFlow-specific neural model.

MatrixFlowCrossLatticeExpert composes three such projections using the
existing gated expert topology:

    down(SiLU(gate(x)) * up(x))

That preserves the familiar gate/up/nonlinearity/down order while changing the
internal computational geometry of each projection.

## 4. Adaptive representation for pretrained weights

The offline compressor measures three possibilities rather than assuming every
matrix is lattice-structured:

1. Shared lattice only. Keep FP16 bases and cores if measured reconstruction
   error is below base_only_tolerance.
2. Shared lattice + INT4 residual. Compute residual = W - W_lattice, quantise it
   with the existing MatrixFlow signed-INT4 groupwise format, and retain the
   hybrid only when it improves relative error over plain INT4 by the
   configured margin and fits the FP16 storage budget.
3. INT4 fallback. If the matrix has no useful shared structure, discard the
   lattice factors and keep the existing packed-INT4 representation.

This is a deliberate safety feature: a dense/unstructured weight matrix should
not pay extra storage merely because a lattice decomposition was attempted.

The residual is quantised. Therefore the hybrid is not lossless. The base-only
path can be highly accurate on a genuinely shared-basis matrix, but it is also
an approximation unless the reconstruction is exact.

## 5. CPU tests performed

The CPU reference and tests ran in this development environment:

- PyTorch 2.10.0+cpu.
- Intel Xeon Platinum 8573C virtualised environment, three visible CPU cores.
- No CUDA device was available in this environment.

All 11 new unit tests passed:

- Shared-basis matrix selects the base-only path.
- Noisy shared-basis matrix selects the lattice + INT4 residual path.
- Unstructured Gaussian matrix selects the plain INT4 fallback.
- Batch projection matches reconstruction from stored factors and residual.
- Storage accounting includes basis, core and residual tensors.
- Invalid tile geometry is rejected.
- A trainable layer initialised from a base-only decomposition matches the CPU
  reference.
- Nonlinear cell gates backpropagate finite gradients.
- A gate/up/down lattice expert executes and backpropagates.
- Trainable parameter count is lower than a dense layer for the tested geometry.
- Invalid neural-layer geometry is rejected.

### OLMoE-sized synthetic control

Configuration: weight shape 1024 × 2048, output/input tile 64 × 128,
lattice rank 8 × 8, two alternating basis-refinement passes, INT4 residual
group size 128.

| Measurement | Shared-lattice synthetic matrix | Unstructured Gaussian control |
|---|---:|---:|
| Selected representation | Lattice + INT4 residual | INT4 fallback |
| Selected weight relative L2 error | 0.08687 | 0.11722 |
| Plain INT4 weight relative L2 error | 0.11731 | 0.11722 |
| Selected storage | 1,163,264 bytes | 1,081,344 bytes |
| FP16 storage reference | 4,194,304 bytes | 4,194,304 bytes |
| Storage reduction vs FP16 | 3.61× | 3.88× |
| Batch-1 output relative L2 error | 0.08731 | 0.11999 |
| Batch-1 output cosine similarity | 0.99620 | 0.99296 |

The shared-lattice synthetic control was generated deliberately from common
row/column latent bases plus Gaussian noise. In that test, the residual hybrid
improved weight relative L2 error by about 26% over the plain INT4 weight
representation, at a modest storage cost. The unstructured control rejected
the extra lattice representation and fell back to plain INT4.

This is evidence that the selector and contraction path behave as intended on
a controlled structure. It is not evidence that pretrained OLMoE weights
have the same structure. The next decisive experiment is to load real gate,
up and down tensors and run the same analysis.

### CPU latency warning

The Python/PyTorch reference is not a CPU acceleration result. In this
three-core environment, the many small contractions and Python dispatches made
the lattice and groupwise INT4 paths much slower than the single dense BLAS
operation. This is expected of an unfused reference implementation. The CPU
tests validate numerical semantics, data layout, parameter gradients and
representation selection; they do not predict GPU speed.

## 6. Trainable parameter example

For an in=2048, out=1024 layer with tile_in=128, tile_out=64 and
rank_in=rank_out=8, the current trainable linear lattice layer has 44,032
parameters including cell and output biases, compared with 2,098,176 for a
dense linear layer with bias: approximately 47.65× fewer parameters.

With nonlinear cell gates enabled, the layer has 48,128 parameters, about
43.60× fewer than the dense layer.

This is a parameterisation count, not a claim of equal accuracy or faster
execution. The nonlinear lattice layer must be trained and evaluated on a
task before it can be considered a replacement for a dense layer.

## 7. Files

- matrixflow_tensor_lattice.py: offline 4D shared-basis fitting, adaptive
  selection, CPU contractions and optional INT4 residual.
- matrixflow_neural_lattice.py: trainable cross-lattice linear/nonlinear
  layers and a gate/up/down expert composition.
- test_matrixflow_tensor_lattice.py: CPU decomposition and projection tests.
- test_matrixflow_neural_lattice.py: gradient, expert composition and
  parameter-count tests.
- benchmark_tensor_lattice.py: synthetic OLMoE-shape and optional real
  checkpoint CPU benchmarking.
- run_tensor_lattice_cpu.bat: Windows CPU test and benchmark launcher.

Run from the repository root:

    python -m unittest -v experiments.moe_expert_v1.test_matrixflow_tensor_lattice experiments.moe_expert_v1.test_matrixflow_neural_lattice
    python experiments/moe_expert_v1/benchmark_tensor_lattice.py --smoke

For one real OLMoE expert, install safetensors and huggingface_hub, then run:

    python experiments/moe_expert_v1/benchmark_tensor_lattice.py --hf-repo allenai/OLMoE-1B-7B-0125-Instruct --layer 0 --expert 0

## 8. Next research gates

1. Test the adaptive decomposition on real OLMoE gate/up/down weights.
2. Capture representative hidden states and compare activation/output error,
   not just weight reconstruction error.
3. Sweep tile geometries, shared ranks and alternating passes; measure
   whether the best axes differ between gate, up and down matrices.
4. Test 2/3/4-bit residual codebooks and per-cell residual scales.
5. Add a GPU contraction kernel that fuses the input projector, core
   interactions, output expansion and residual accumulation.
6. Profile the nonlinear cell-gated network on a small training task before
   considering it for a model architecture.

The central hypothesis is that some neural weight tensors have reusable
structure across more than one axis. MCLP gives us a concrete CPU-testable
mechanism to discover and exploit that structure rather than assuming it.


## 9. Nonlinear layer training check

The trainable cell-gated module was also tested with a CPU teacher/student
experiment. A fixed teacher and an independently initialised student shared the
same 4D architecture; the student learned the teacher's outputs from 256 input
vectors using Adam and ordinary PyTorch backpropagation.

Configuration: 32 input features, 16 output features, input tile 8, output
tile 4, latent ranks 3 × 2, nonlinear cell gates enabled, 300 optimisation
steps, learning rate 0.02.

| Metric | Result |
|---|---:|
| Initial MSE | 0.1535608 |
| Final MSE | 0.00014184 |
| MSE reduction | approximately 1,083× |
| Student parameters | 336 |

This validates that the new nonlinear parameterisation can learn a mapping
within its own architecture. It does not test generalisation, language modelling,
or parity with a dense transformer layer. The repeatable demonstration is
train_tensor_lattice_demo.py; the CPU CI runs a shorter 80-step version and
checks that the loss falls by at least 5×.
