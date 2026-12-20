# MatrixFlow NPU Compute-Unit Blueprint

## Objective

The target is a modular compute fabric that treats a neural workload as a
multidimensional recurrent dataflow graph rather than only a stack of dense
2D matrix multiplications. The unit combines local feature cells, shared
relation transforms, expert-specific corrections, multiple spatial scales,
feedback paths and event-triggered work scheduling.

This document is a hardware-oriented proposal based on the current CPU
reference experiments. It is not a completed RTL design or measured ASIC/FPGA
implementation.

## 1. Logical processing unit

A MatrixFlow Cell Processing Element (CPE) is a local unit assigned to one or more
lattice cells. It owns:

- a local state vector and drive/input register;
- a feature-cell mask and importance scores;
- access to shared relation-weight tiles;
- access to selected expert low-rank cores;
- a nonlinear gate/activation unit;
- a change detector;
- an outgoing event generator.

The compute unit does not need to wait for a global layer-wide barrier. When
its input dependencies are ready, it evaluates its local state transition.
If the state changes enough, it emits events to affected neighbours and to
the next/previous scale.

## 2. Dataflow inside one cell update

1. **Receive event:** accept a message from a lateral neighbour, a finer
   cell, a coarser cell, or an external input.
2. **Read local state:** retrieve the cell's previous state and current drive.
3. **Route:** choose the top-k expert cores using the numeric router. The
   GF(16) mode uses a separate deterministic symbol router.
4. **Select feature cells:** evaluate all feature cells, or use the weight-aware
   score or interaction-aware sketch to select a fraction.
5. **Project:** apply the shared relation transform for the selected feature
   cells.
6. **Add expert correction:** evaluate only the selected experts' low-rank
   corrections.
7. **Combine:** accumulate neighbour messages with local drive and bias.
8. **Nonlinear update:** apply activation and gate/relaxation.
9. **Compare:** detect whether the local state crossed the configured update
   threshold.
10. **Propagate:** schedule only the connected destination cells that depend
    on the changed state.

A feature-cell selection mask is local to a message projection. An event queue
selection is local to node scheduling. These are two distinct ways to avoid
unnecessary work and should have separate counters.

## 3. Multidimensional fabric

The logical fabric has four link classes:

- **Lateral links:** adjacent cells along each tensor axis, including optional
  diagonal cross-axis links.
- **Fine-to-coarse links:** aggregate local detail into a parent cell.
- **Coarse-to-fine links:** send broader context back down to children.
- **Self-feedback:** mix the cell's previous state into its next transition.

The pyramid can be built from different extents in each dimension, for
example:

    16 x 16 x 8
       8 x  8 x 4
       4 x  4 x 2
       2 x  2 x 1
       1 x  1 x 1

The geometry need not be cubic or symmetric. The address generator should
retain explicit coordinates and level information; flattening should be a
physical storage decision, not a mathematical requirement of the algorithm.

## 4. Proposed physical organization

### Compute tile

A practical first RTL/CUDA target is a 32 x 32 output/input tile divided into
smaller local subtiles. The tile is a scheduling and memory-reuse boundary,
not a claim that every operation should execute in one monolithic array.

Suggested elements:

- packed INT4 weight read path with per-row/per-group scale metadata;
- FP16/FP32 accumulation for ordinary numeric neural operations;
- low-rank expert core lanes that reuse the shared input projection;
- a feature-cell scoring unit supporting scalar weight-energy and
  per-feature column-energy scores;
- an optional sketch projection/reduction unit for interaction-aware
  cell selection;
- a vector activation/gate unit;
- an optional GF(16) symbol ALU with XOR add and polynomial multiply;
- local state registers and change detection.

The first implementation should use small tiles (for example 8 x 8 subtiles)
to validate data reuse and event fan-out before scaling to the 32 x 32
boundary.




### Expert-bank preparation and residual tile store

The expert bank should be prepared offline, separately from token-time
execution. The shared 5D lattice provides a base representation; calibration
vectors from the actual gate/up/down projection inputs rank residual tiles
by expected output impact. Quantization-aware scoring measures the expected
output-error reduction from storing each residual as signed INT4.

The prepared bank contains:
- shared row/column bases and expert interaction cores;
- selected residual tile coordinates (expert, output-cell, input-cell);
- packed signed-INT4 tile payloads and per-row/group scales;
- per-projection calibration error and storage reports.

At inference, the router identifies selected experts, the tile address
generator fetches only those experts' residual tiles, and the local tile
engine combines base plus residual correction. This preparation-time residual
selection is distinct from token-time active input-cell selection and
event-driven node updates. Their counters and memory budgets should remain
separate.

### Feature-cell selection datapath

The software reference currently compares three selector families:

- **Weight-energy:** low-cost activation norm multiplied by precomputed matrix
  Frobenius energy for a cell.
- **Column-energy:** activation squared per input feature weighted by the
  corresponding precomputed column energy, then reduced across the cell.
- **Interaction sketch:** estimates each cell's output contribution in a
  compact output space and greedily accounts for reinforcement/cancellation.

A 128-feature synthetic projection test found the scalar weight-energy score
was the better starting point. At a 50% cell budget, weight-energy and
column-energy both produced about 9.45% relative output error, while the
column score used more estimated work. At a 75% budget, column-energy reduced
error only from 4.326% to 4.266% but increased the total MAC ratio from 0.833
to 0.924. These measurements are synthetic and include recurrent feedback;
they do not establish real model accuracy.

The hardware should therefore support the selector interface as a pluggable
unit, but keep scalar weight-energy as the initial low-cost policy. Column
energy and interaction sketches should be enabled only when a calibrated
workload demonstrates a quality benefit large enough to pay for their score
calculation, metadata and additional event propagation.

### Per-expert feature-cell gate

The expert correction path may include a local nonlinear gate before the
low-rank result is expanded into the node output vector:

    latent = expert_right[e, relation, cell] * input_cell
    gated_latent = SiLU(latent) * sigmoid(latent * slope[e,relation,cell] + bias[e,relation,cell])
    expert_correction = expert_left[e,relation] * gated_latent

This brings the per-cell gated neural-MoE operation into the same tile update
that performs feature-cell selection, expert routing and recurrent feedback.
A selector sketch must model the gated latent, not approximate it using a
purely linear expert matrix. The weight-energy selector remains an explicitly
approximate proxy. Nonlinear cell gates are opt-in: randomly initialized gates can
alter recurrent stability and require training/calibration before deployment.

### Memory hierarchy

1. **Cell state store:** current and next state vectors for active local cells.
2. **Shared weight store:** shared relation matrices, packed by feature cell.
3. **Expert core store:** low-rank expert factors and router metadata.
4. **Selector metadata store:** precomputed cell weight energies, per-input
   feature column energies, and optional projected interaction sketches.
   These are reused across tokens/updates; each selector has a distinct compute
   and storage cost.
5. **Event buffer:** compact destination IDs with duplicate suppression.
6. **Coarse-state store:** parent-level summaries and feedback vectors.

The most important locality objective is to keep state, edge metadata and the
currently selected weight cells close to the compute unit. A design that saves
MACs but repeatedly fetches scattered weights may still lose overall.

## 5. Number systems are separate execution modes

### Numeric neural mode

- Dense FP16/FP32 reference.
- Packed signed INT4 shared transforms with scale metadata.
- Expert-specific low-rank corrections.
- Nonlinear activation and gated feedback.

INT4 is approximate numeric quantization. It is not the same as four-bit
finite-field arithmetic.

### GF(16) symbol mode

- Four-bit values represent elements of GF(16).
- Addition is XOR.
- Multiplication uses the selected irreducible polynomial.
- Nonlinear state transitions use a 16-entry LUT.
- A symbol-state snapshot may be reversibly transformed and nibble-packed.

This path is suited to compact state machines, symbolic routing, parity-like
logic and finite-state reservoir experiments. It is not a drop-in replacement
for floating-point transformer projections.

### Reversible nibble representation

The triangular lattice shear is lossless. It can transform symbol state
before storage/transport and invert it exactly on read. It should only be
placed inside the compute datapath if a later experiment proves that an
operation can consume the transformed representation without paying a full
inverse-transform cost.

## 6. Clockless / asynchronous control

A physical clockless version still has to manage propagation delay. Removing a
global clock does not remove timing, hazards or the need to know when a result
is valid.

A plausible control protocol is local request/acknowledge:

- a sender places stable payload data and raises request;
- the receiver captures the payload and acknowledges;
- the sender releases or advances the payload after acknowledgement;
- a local completion tree or token protocol determines when a region is
  quiescent;
- event buffers provide backpressure when downstream cells are busy.

A four-phase return-to-zero handshake is a straightforward initial protocol
to model; a two-phase transition-signalling protocol can be evaluated later.
The RTL must explicitly address metastability at asynchronous boundaries,
hazard-free control, arbitration, deadlock, livelock and global completion
detection. A software event queue is only an algorithmic model of this idea.

## 7. First measurements

The current event-versus-synchronous CPU smoke comparison used a synthetic
2 x 2 x 2 base grid plus one coarse root (9 nodes), feature width 4, two
scales, four experts and top-2 routing:

| Measure | Event-driven | Synchronous |
|---|---:|---:|
| Node evaluations | 409 | 441 |
| Converged | Yes | Yes |
| Wall time | 113.84 ms | 121.80 ms |

The relative L2 difference between final states was 0.00988; maximum absolute
difference was 0.00654. Event-driven execution used about 7.3% fewer node
evaluations and had a wall-time ratio of 0.935 in this tiny Python CPU
measurement. This is a baseline, not evidence of large-scale acceleration.
The software scheduler overhead is substantial and the state trajectories
are not identical.

## 8. Logical data-movement counters

The software reference reports neighbour messages and logical state payload
bytes alongside arithmetic. For one node update, it counts the target's own
state vector plus one state vector for each incoming edge as logical reads,
and one updated state vector as a logical write. It also records the number
of relation messages and router/gate controller MACs.

These counts are not bus transactions. They are a dataflow lower-level model
that excludes cache-line granularity, weight-store reuse, allocator traffic,
and physical bus protocol overhead. The hardware stage must measure those
effects with cache/bandwidth counters and RTL power/timing reports.

## 9. Engineering gates

**Gate A — mathematical reference**
- Keep float32, INT4 and GF(16) semantics separately testable.
- Check exact full-cell execution against a dense reference.
- Bound finite-state event execution and report possible cycles.
- Compare event and synchronous final-state error.
- Compare weight-energy, column-energy and interaction selectors with
  selector arithmetic included in the cost model.
- Verify packed INT4 cell execution against the floating reference.

**Gate B — software kernel**
- Replace Python edge lists with contiguous CSR-like incoming/outgoing arrays.
- Batch multiple node updates where dependencies allow.
- Fuse selected-cell projection, expert correction and activation.
- Count bytes read/written and edge messages.
- Benchmark against a well-optimized synchronous baseline, not a Python loop.

**Gate C — GPU**
- Implement one fused tile kernel on CUDA.
- Profile on the actual RTX 3060 and compare launch-inclusive wall time.
- Measure packed weight bandwidth, cache hit rates, occupancy and active-cell
  fraction.
- Add prompt-prefill/batched execution only after single-cell correctness.

**Gate D — asynchronous hardware**
- Define the event payload and local handshake.
- Build a small RTL tile and verify with simulation/formal checks.
- Test reset, backpressure, simultaneous events, deadlock and completion.
- Scale the tile mesh only after local correctness is established.

## 10. Falsifiable central hypothesis

A MatrixFlow unit should be able to preserve useful output quality while
reducing the number of feature-cell contractions and node updates through
multidimensional connectivity, expert reuse, recurrent local state and
change-triggered execution.

The hypothesis fails if the selector and event overhead, metadata traffic,
or feedback fan-out costs more than the skipped arithmetic. The next
experiments therefore need to report output error, node updates, selected
feature cells, edge messages, bytes moved, convergence and elapsed time
together.
