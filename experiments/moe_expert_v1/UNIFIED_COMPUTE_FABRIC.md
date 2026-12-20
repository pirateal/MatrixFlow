# MatrixFlow Unified Multidimensional Compute Fabric

## Purpose

This is the integration layer for the MatrixFlow NPU experiments. It brings
the most compatible mechanisms into one executable reference fabric:
N-dimensional multi-resolution topology, lateral and bidirectional scale
feedback, nonlinear recurrent updates, event scheduling, shared transforms,
top-k expert routing with low-rank expert corrections, packed signed-INT4
numeric weights, exact GF(16) symbol computation, and reversible nibble
snapshots for symbol-state transport.

This is a CPU architecture probe, not a production runtime, physical
clockless circuit or demonstrated speedup.

## Keep the number systems distinct

| Path | Meaning | Arithmetic |
|---|---|---|
| float32 | Numeric recurrent neural state | Real-valued MAC, tanh and sigmoid |
| int4 | Compressed numeric relation weights | Signed -7..+7 weights, FP32 reference accumulation |
| gf16 | Four-bit finite-field symbols | GF(16) multiply, XOR addition and symbol LUT |
| reversible snapshot | Lossless symbol-state representation | Reversible neighbour shear and nibble packing |

GF(16) symbols are not IEEE floating-point FP4 and are not signed INT4.
The reversible symbol transform preserves the array exactly. It is not a
compression ratio or an acceleration claim.

## Unified architecture

### Geometry

A base shape such as (8, 8, 4) creates a pyramid:

    (8, 8, 4) -> (4, 4, 2) -> (2, 2, 1) -> (1, 1, 1)

Every coordinate contains a feature vector. Connections include neighbours
along every axis, diagonal edges coupling pairs of axes, fine-to-coarse parent
links and coarse-to-fine feedback links. The graph is recurrent inside each
scale and between scales.

### Numeric dataflow

The float32 and signed-INT4 modes use a shared relation projection with a
low-rank correction from each selected expert. The node's state drives a
top-k router. Messages are accumulated by relation, passed through a nonlinear
candidate activation, and blended with prior state through a gate.

For node v:

    E_v = top-k(router(h_v))
    m_(u->v) = shared_r(h_u) + sum_e route_weight_e * expert_core_(e,r)(h_u)
    a_v = drive_v + bias_v + sum_(u,r) m_(u->v)
    c_v = tanh(a_v)
    g_v = sigmoid(self_gate(h_v) + sum_(u,r) gate_r(h_u))
    h_v <- h_v + relaxation * (g_v*c_v + (1-g_v)*h_v - h_v)

The INT4 mode packs the shared relation matrices by input cell and uses the
existing packed-INT4 decoding primitives inside selected-cell execution. Expert low-rank corrections, router, gates and
state remain FP32. Consequently only the shared relation transforms receive
INT4 storage savings in this first integration. This reference path is not
fused and makes no speed claim.

### Symbol dataflow

GF(16) has four relation transforms per expert: lateral, fine-to-coarse,
coarse-to-fine and self-feedback. An XOR-derived router selects one expert
per node. Transformed messages combine by XOR, then a 16-entry nonlinear
transition table updates the state. A changed symbol schedules downstream
nodes. This is exact finite-field recurrent computation, not a floating
neural network approximation.

The symbol state can be transformed across its spatial axes with the
reversible lattice shear and packed two nibbles per byte. Restoring the
snapshot recovers every symbol exactly.


### Adaptive input-cell execution

The numeric path partitions the feature axis into cells. Three optional
selectors can choose a subset of input cells for each incoming message:

- **Weight-energy:** ranks each cell using the activation-vector energy
  multiplied by the precomputed shared/expert weight Frobenius energy. This is
  cheap, but assumes each cell's input energy is distributed isotropically.
- **Column-energy:** weights each input feature's squared activation by the
  corresponding diagonal weight-column energy, then sums within the cell.
  It retains more feature-specific information than one scalar cell norm,
  while remaining cheaper than building a full activation/weight covariance.
- **Interaction-aware:** projects each cell's candidate contribution into a
  small precomputed output sketch, then greedily selects cells that best
  reduce the remaining sketch residual. The residual step accounts for
  reinforcement and cancellation between cells.

Only selected cells are evaluated by the exact numeric message path. These
selectors are different approximations of expected contribution; they are
not interchangeable. The score calculation work is counted separately from
the exact cell projections and sketch reconstruction. The interaction sketch
has its own metadata and scoring cost. The current Python implementation is
not a fused low-level kernel, so a lower operation estimate does not imply
lower wall time.

Set the constructor options:

    tile_in=16
    cell_selector="column_energy"  # "all", "weight", "column_energy", "interaction"
    active_fraction=0.75
    sketch_dim=4

An active fraction of 1.0 evaluates every cell and is the exact full-cell
reference. Lower fractions trade output fidelity for fewer exact cell
contractions. Results report cells_executed, cells_skipped, selector_score_macs,
exact_message_macs, sketch_message_macs, and total numeric MAC estimates,
separately from event scheduling and logical state traffic.


### Nonlinear expert-specific feature-cell gates

The numeric path now also carries the nonlinear cell-gating mechanism from
the trainable neural-MoE experiments. For expert e, relation r and input cell
c, the low-rank latent is:

    z_(e,r,c) = R_(e,r,c) x_c
    q_(e,r,c) = SiLU(z) * sigmoid(z * slope_(e,r,c) + bias_(e,r,c))
    expert_message = L_(e,r) q_(e,r,c)

The shared relation projection is still evaluated once. The expert-specific
latent gate changes each selected correction before it is expanded into the
node feature space. This creates a nonlinear computation at the feature-cell
level in addition to the node-level tanh/gate update.

For interaction-aware selection, the small output sketch uses P @ L and the
same gated latent, so its estimated per-cell contribution corresponds to the
nonlinear exact message path. The sketch residual is reconstructed with
P.T @ residual only when residual correction is enabled. Projection rows are
orthonormal, making this the least-squares projection of the omitted output
onto the sketch subspace.

The weight-energy selector remains a static linear-energy proxy; it does not
fully model the nonlinear gate. It may rank cells imperfectly. The benchmark
reports gate evaluations separately from multiply-accumulate estimates.

Nonlinear cell gates are opt-in (nonlinear_cell_gates=True). With random
untrained gate parameters they can change the recurrent system's stability;
keep them disabled for the stable baseline, then train/calibrate the gate
parameters and test bounded convergence before enabling them in a workload.

### Logical traffic and control-work accounting

Each run now reports:
- processed neighbour-edge messages;
- logical state-vector bytes read (one target state plus one vector per incoming edge);
- logical state-vector bytes written (one vector per node update);
- controller MAC estimates for router scores and relation-gate projections;
- exact selected-cell MACs and sketch MAC estimates;
- nonlinear expert-cell gate evaluations.

The state payload byte counts describe logical values consumed by the algorithm,
not physical DRAM transactions. They do not include cache-line effects, shared
weight fetch/reuse, allocator overhead, or write combining. The numeric MAC
estimate includes message projection, sketch work and controller MACs, but
does not count nonlinear activation instructions or simple vector adds. These
counters are a first architectural cost model; a fused CPU/CUDA kernel must
replace them with hardware counters and measured memory traffic.

### Scheduling

The event scheduler evaluates seeded nodes, then schedules downstream nodes
only when a state change exceeds the threshold (or any symbol changes in the
GF(16) path). Duplicate pending events are suppressed. It reports node
evaluations, changed nodes, maximum queue depth, convergence and event-budget
exhaustion.

A synchronous full-node Jacobi schedule is also provided as a baseline. The
key next comparison is equal stopping tolerance and output quality, measuring
node evaluations, edge messages, bytes moved and elapsed time. Event-driven
execution is not automatically cheaper: dense recurrent activity can wake
most of the graph.


## First measured schedule baseline

The CPU CI smoke run used a synthetic 2 x 2 x 2 base grid plus one coarse
root (9 nodes), width 4, two scales, four experts, top-2 routing and
threshold 0.0005. Both schedules converged:

| Metric | Event-driven | Synchronous |
|---|---:|---:|
| Node evaluations | 409 | 441 |
| Wall time | 113.84 ms | 121.80 ms |

The final-state relative L2 difference was 0.00988 and maximum absolute
difference was 0.00654. Event mode used about 7.3% fewer node evaluations;
wall-time ratio was 0.935. This is a tiny synthetic Python/PyTorch smoke
measurement, not evidence of a large-scale or hardware speedup.


## Wider feature-cell selection baseline

A second synthetic run used a 2 x 2 base lattice plus one 1 x 1 parent
(5 nodes), width 128, eight 16-wide input cells, four experts, top-2 routing,
rank 4 and a 50% active-cell budget. Nonlinear expert-cell gates were disabled
for this baseline.

| Selector | Active cells | Relative L2 error vs full-cell event | Total numeric MAC ratio vs full-cell |
|---|---:|---:|---:|
| Interaction sketch | 50% | 0.1753 | 0.6426 |
| Weight-energy | 50% | 0.09452 | 0.6708 |
| Column-energy | 50% | 0.09455 | 0.6755 |
| Weight-energy | 75% | 0.04326 | 0.8333 |
| Column-energy | 75% | 0.04266 | 0.9236 |
| Weight-energy | 87.5% | 0.02916 | 0.9340 |

Both event-driven runs and their full-cell references converged. The total
numeric MAC ratio includes exact selected-cell projections, selector scoring,
interaction sketch work where present, and router/relation-gate controller
MACs. It does not count nonlinear activation instructions or simple vector
arithmetic.

Column-energy did not improve the overall trade-off in this test. At 50% cells
it produced effectively the same output error as scalar weight-energy, while
scoring cost rose from 154,432 to 390,144 estimated MACs. At 75% cells it
reduced relative error only from 4.326% to 4.266%, but the total MAC ratio
increased from 0.8333 to 0.9236. It also activated more recurrent nodes
(292 versus 265), increasing downstream work. The extra per-feature detail
is not paying for itself in this geometry.

The weight-energy selector was the best measured selection strategy here.
Even so, its Python path was slower in wall time than the corresponding
full-cell reference: at 50% cells, about 406.7 ms versus 347.5 ms; at 75%,
about 507.2 ms versus 343.7 ms; at 87.5%, about 587.2 ms versus 362.3 ms.
The selectors and Python per-cell dispatch dominate the current reference.
This is evidence for a fused-kernel work-reduction hypothesis, not a software
speedup.

The 75% weight-energy point is the most balanced candidate from this random
test, but its 4.326% output error still needs to be reduced and verified on
real model activations. The 87.5% point is more accurate but saves little
total arithmetic. These are synthetic random network measurements, not
pretrained OLMoE or language-model results.
This is a small random synthetic recurrent fabric, not an OLMoE checkpoint or
language-model accuracy test. The results suggest sweeping higher active
fractions and using calibration-informed residuals before choosing a default.
They also show why counting skipped feature cells alone is not sufficient:
the interaction selector's sketch work must be charged against saved
projections.

## How previous research maps into this design

| Existing experiment | Integrated role or follow-on |
|---|---|
| multiscale_feedback_lattice.py | Multi-resolution geometry and two-way scale feedback |
| clockless_hyperlattice.py | Event queue, change-triggered updates and nonlinear recurrence |
| matrixflow_neural_moe.py | Shared structure, expert-specific cores and top-k routing |
| matrixflow_int4.py | Packed numeric relation matrices |
| fp4_gf16_lattice.py | Exact symbol contraction and nonlinear symbol LUT |
| fp4_reversible_lattice.py | Lossless reversible state snapshots |
| interaction_lattice.py | Interaction-aware sketch scoring for incoming feature cells |
| activation_aware_residual.py and quantization_aware_residual.py | Calibration-based residual precision allocation |
| adaptive_lattice.py and weight_aware_lattice.py | Token/node-specific active-cell selection, now integrated into the numeric message path |

The residual selectors and event scheduling solve different problems.
Residual selectors prioritize weight tiles using activation impact;
event scheduling prioritizes node recomputation using state change. They
should be joined only with separate scores and correct cost accounting.

## Run

From this directory:

    python -m unittest -v test_matrixflow_unified_fabric.py

## Limitations

1. Python loops and per-edge PyTorch operations dominate this reference.
2. INT4 storage currently applies to shared relation matrices only.
3. GF(16) is a distinct algebra, not FP4 approximation to float.
4. Event-queue exhaustion is a numerical stopping condition, not proof of
   global stability or unique fixed-point convergence.
5. Software event scheduling is not a physical clockless implementation.
   Hardware requires local handshakes, arbitration, hazard control,
   metastability strategy, completion detection and livelock handling.
6. No RTX 3060 execution or CUDA speedup is claimed.
7. The synchronous path is a first Jacobi baseline; carefully matched
   asynchronous/synchronous final-state comparisons remain to be measured.

## Next engineering programme

1. Sweep dimensionality, levels, width, expert count, top-k, rank and threshold.
2. Compare event and synchronous schedules at matched final-state error.
3. Instrument edge messages and bytes transferred, not only arithmetic count.
4. Add interaction-aware incoming-message pruning and calibration-aware expert
   residual placement behind independent switches.
5. Convert edge lists to contiguous arrays and fuse node-tile execution.
6. Profile cache blocking on CPU, then port the validated inner loop to CUDA.
7. Only after the algorithm is stable, map relation channels to an
   asynchronous hardware unit with explicit completion protocols.
