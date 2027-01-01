# MatrixFlow Tensor Networks + ZH-Calculus R&D

This isolated research track follows the 2027-01-01 Tensor Networks + ZH-Calculus proposal. It starts with a small, exact, CPU-first tensor-network intermediate representation (MFTN), then adds contraction planning and a carefully scoped Boolean ZH-inspired rewrite layer.

## Guardrails

- This is an experimental representation for MatrixFlow's programmable circuit model and cache-local execution; it does not imply physical FPGA execution.
- Exact Boolean semantics are the first acceptance criterion. Approximation, truncation, SAT/#SAT and GPU work come later.
- Keep dense small-gate fast paths. A tensor-network representation is not automatically faster than direct Boolean evaluation.
- Benchmark against equivalent scalar and existing MatrixFlow baselines, including conversion and contraction-planning overhead.
- Do not claim low-energy or speedup benefits without direct measurements.
- Keep this branch isolated; do not merge to main without approval.

## Stages

### A1 — Minimal MFTN IR (current)
- Typed tensor nodes with named indices and explicit dimensions.
- Boolean gate tensors for AND, XOR, NOT and COPY.
- Pairwise exact contraction with index validation.
- Unit tests for gate truth tables, contraction semantics and malformed networks.

### A2 — Circuit frontend
- Convert small Boolean netlists into MFTN.
- Define boundary/input/output conventions and deterministic index ordering.
- Round-trip MFTN results against exhaustive truth tables.

### B1 — Contraction planner
- Compare greedy pairwise contraction against exhaustive optimal order for small networks.
- Track peak intermediate element count, FLOPs and wall time.
- Add treewidth-inspired heuristics only after a reliable baseline exists.

### B2 — ZH rewrite research
- Implemented a real 0/pi phase subset: Z spiders, X spiders (unnormalised parity convention), H-box tensors, and a normalized Hadamard edge.
- Implemented local same-colour spider fusion across exactly one shared leg. The rewrite checks the input generators and verifies the contracted tensor equals the fused canonical generator before returning it; 0/pi phases add modulo two.
- Verified the exact Hadamard color-change identity: conjugating a Z spider by rank-two H-box legs produces twice the corresponding X spider under the unnormalised H-box convention.
- This is a small, tested generator/rewrite subset, not a complete ZH-calculus implementation. General phases, arbitrary graph rewriting, and a complete calculus rule set remain out of scope until specified.
- Scalar and normalization conventions are explicit: the X spider uses an unnormalised parity tensor; the two-leg Hadamard is normalized.

### Later gates
- MPS/TT and tree tensor-network forms; compression only with explicit error bounds.
- CPU cache-local kernels, then optional GPU backends.
- Track C (#SAT/model counting) only after A/B correctness and scaling evidence.

## Acceptance tests

1. Every Boolean gate agrees with its truth table.
2. Contraction preserves the exact represented function.
3. Random small circuits agree with an independent scalar evaluator.
4. Report tensor element counts and peak intermediate size.
5. Performance comparisons separate IR construction, planning, contraction and end-to-end time.

## Initial runtime comparison context

The completed upstream-vs-ik_llama.cpp comparison is recorded on the sibling branch `matrixflow-ai-fabric-runtime-compare-v1` in `experiments/ai_fabric/RUNTIME_COMPARISON.md`. It motivates kernel inspection but is not itself evidence for tensor-network acceleration.


## Current implementation status

- Minimal Boolean tensor primitives and exact pairwise contraction are implemented.
- The netlist frontend supports AND/OR/XOR/NAND/NOT and explicit COPY fan-out (one input wire to two named output wires). Every wire is constrained to one consumer unless copied.
- A validated TensorNetwork IR records open legs and pairwise bond indices, checks global dimensions, and rejects implicit hyperedges unless represented by explicit COPY/spider tensors.
- An independent scalar evaluator provides a second implementation for exhaustive truth-table equivalence checks, including seeded generated gate chains.
- The compiler rejects output wires that are also consumed unless an explicit COPY node branches the signal.
- Greedy contraction planning now completes connected contractions before forming outer products between disconnected components. The planner rejects indices appearing in more than two tensors; multiway connections must be represented explicitly with COPY or spider nodes.
- An exact contraction-order oracle uses subset dynamic programming (O(3^n) partitions, with Pareto-frontier states per subset), searches up to eight tensors, and globally minimizes peak intermediate elements first and estimated multiply-add work second. Keeping nondominated (peak, work) pairs is necessary: a later parent intermediate can mask a child's peak difference, exposing a lower-work subplan that a single lexicographic state would discard. Planning uses shape-only metadata and does not contract or copy tensor data. It is a small-network reference, not a production planner.
- The benchmark harness separates compilation, planning, planned contraction, planned end-to-end time, and scalar truth-table evaluation. It reports output tensor size and symbolic work/memory estimates.
- A tensor-train/MPS path now supports exact TT-SVD and optional bond-dimension or relative-cutoff truncation, with a conservative accumulated Frobenius-error bound.
- Exact model counting now covers both supported deterministic Boolean circuits and a CNF frontend. The CNF compiler creates clause truth tensors and one Z-spider equality tensor per variable, then contracts the network to a scalar count.
- GitHub Actions runs exact tests and benchmark sweeps on Ubuntu x86-64 and ARM64.

## Verified benchmark snapshot (2027-01-01)

Workflow run [#53091560927](https://github.com/pirateal/MatrixFlow/actions/runs/53091560927) passed on both architectures. Each measurement is the median of five repetitions inside one runner job; values are milliseconds. The benchmark builds a small Boolean gate chain and verifies every output assignment exactly against the independent scalar evaluator.

| Width (input bits) | x86-64 end-to-end | x86-64 scalar | ARM64 end-to-end | ARM64 scalar |
|---:|---:|---:|---:|---:|
| 3 | 0.093 | 0.033 | 0.034 | 0.012 |
| 4 | 0.166 | 0.079 | 0.055 | 0.029 |
| 6 | 0.433 | 0.442 | 0.145 | 0.165 |
| 8 | 0.896 | 2.196 | 0.301 | 0.826 |
| 10 | 1.627 | 6.784 | 0.548 | 4.011 |
| 12 | 1.831 | 33.437 | 0.934 | 19.007 |

Interpretation and limits:
- For this specific chain, the complete MFTN path (compile + plan + contract) becomes competitive around width 6 and is faster than the Python scalar reference at larger widths.
- The narrow cases lose because fixed compilation/planning overhead dominates.
- This is a proof-of-concept comparison against a Python dictionary-based scalar evaluator, not an optimized native Boolean baseline and not a general MatrixFlow speedup claim.
- The tensor result is a dense truth table with 2**(width + 1) elements; this benchmark does not demonstrate scaling to large circuits or reduced asymptotic complexity.
- x86-64 and ARM64 values are within-job observations and should not be interpreted as a controlled cross-architecture ranking.

## Next engineering steps

1. Add randomized generated circuits and stronger exhaustive equivalence tests, including multiple COPY levels and output fan-out.
2. Add a measured contraction-order comparison (greedy vs exhaustive oracle) across small graph families, recording plan time, peak intermediate size and work.
3. Specify a tiny, formal Boolean/phase-free rewrite subset with explicit preconditions and exhaustive equivalence checks. Keep it clearly separate from full ZH-calculus claims.
4. Explore tree tensor networks / MPS only after the dense exact reference is stable; track approximation error explicitly if truncation is introduced.
5. Compare against optimized native scalar and existing MatrixFlow FP4 kernels before making performance claims.


## Planner comparison snapshot (2027-01-01)

Workflow run [#53092267208](https://github.com/pirateal/MatrixFlow/actions/runs/53092267208) passed the greedy-versus-exact comparison on both architectures. The table shows six-tensor networks; planner timings are medians of three measured repetitions after a warm-up.

| Graph family | Greedy peak elements | Exact peak elements | Greedy work estimate | Exact work estimate |
|---|---:|---:|---:|---:|
| Chain | 64 | 64 | 256 | 224 |
| Ring | 64 | 64 | 480 | 448 |
| Star | 64 | 64 | 640 | 640 |

The exact optimizer found a lower estimated operation count for the chain (12.5% lower) and ring (6.7% lower), with no peak-intermediate reduction in these examples. The star had no improvement.

At six tensors, greedy planning took roughly 0.13–0.20 ms on these runners; exact planning took roughly 3.2–4.9 ms. The exact planner is therefore a validation oracle, not the runtime default. The new subset-DP implementation is substantially faster than the original pair-sequence search, but remains exponential and capped at eight tensors. The next sweep extends to the full eight-tensor limit.


## Tensor-train / MPS compression snapshot (2027-01-01)

Workflow run [#53092599115](https://github.com/pirateal/MatrixFlow/actions/runs/53092599115) passed on x86-64 and ARM64. The benchmark uses a deliberately structured sum of two rank-one outer products, applies a relative singular-value cutoff of 1e-12, and checks reconstruction against the reported error bound.

| Tensor width | Dense elements | TT storage elements | Compression ratio | Max bond |
|---:|---:|---:|---:|---:|
| 8 | 256 | 56 | 4.57x | 2 |
| 12 | 4,096 | 88 | 46.55x | 2 |
| 16 | 65,536 | 120 | 546.13x | 2 |

At width 16, the dense tensor occupies 524,288 bytes while the TT cores occupy 960 bytes. Reconstruction remained within the reported numerical tolerance on both architectures. Decomposition took roughly 36–43 ms and reconstruction roughly 0.42–0.52 ms in these jobs.

This demonstrates strong storage compression for a low-rank structured tensor, not a general compression ratio for arbitrary tensors and not a compute-speedup claim. Random/high-rank tensors may need much larger bonds, and TT-SVD conversion cost must be included when evaluating end-to-end workloads. Truncation remains opt-in and carries an explicit error bound.


## TT compression of compiled MFTN circuits (2027-01-01)

Workflow run [#53092771481](https://github.com/pirateal/MatrixFlow/actions/runs/53092771481) applied TT-SVD directly to the dense output tensors of the compiled Boolean gate-chain circuits. Both x86-64 and ARM64 passed exact-within-tolerance reconstruction checks.

| Input width | Dense truth-tensor elements | TT storage elements | Storage ratio | Max bond |
|---:|---:|---:|---:|---:|
| 4 | 32 | 40 | 0.80x | 3 |
| 6 | 128 | 66 | 1.94x | 3 |
| 8 | 512 | 100 | 5.12x | 3 |
| 10 | 2,048 | 98 | 20.90x | 3 |
| 12 | 8,192 | 166 | 49.35x | 4 |

At width 12, the dense circuit truth tensor was represented by 166 TT elements, a 49.35x storage reduction, with a reported Frobenius error bound around 1.5e-12 and measured reconstruction error around 1.9e-12.

Important limitation: this experiment first materializes the dense MFTN output tensor and then compresses it. It proves the circuit function has a compact TT representation, but does not yet reduce the peak memory required to produce that dense tensor. The next step is direct TT-aware contraction or streaming construction so the dense intermediate can be avoided.


## Exact model-counting prototype (2027-01-01)

Workflow run [#53092801049](https://github.com/pirateal/MatrixFlow/actions/runs/53092801049) passed exact count comparisons against independent scalar enumeration on both architectures.

| Input width | Gate count | Models (output=1) | Tensor contraction x86-64 | Scalar enumeration x86-64 | Tensor contraction ARM64 | Scalar enumeration ARM64 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3 | 10 / 16 | 0.729 ms | 0.083 ms | 0.248 ms | 0.030 ms |
| 8 | 7 | 176 / 256 | 4.021 ms | 2.335 ms | 1.366 ms | 0.851 ms |
| 12 | 11 | 2,816 / 4,096 | 7.406 ms | 28.796 ms | 4.278 ms | 19.073 ms |
| 16 | 15 | 45,056 / 65,536 | 16.917 ms | 591.821 ms | 9.644 ms | 394.390 ms |

The tensor-contraction path was slower on the small cases because of setup and planning overhead, but at width 16 it was about 35x faster than the Python scalar enumerator on x86-64 and 41x on ARM64. Its reported peak intermediate tensor size remained 8 elements in this chain, and the symbolic work estimate grew linearly with gate count.

This is a promising result for low-treewidth structured circuits, not a general #SAT speedup. The scalar comparison is a Python reference enumerator, not an optimized native solver or a state-of-the-art SAT/#SAT engine. The implemented scope is deterministic acyclic Boolean netlists with explicit COPY semantics; arbitrary CNF, cyclic constraints and general #SAT remain future work.


## Direct chain-to-TT compilation (2027-01-01)

Workflow run [#53093089158](https://github.com/pirateal/MatrixFlow/actions/runs/53093089158) passed on x86-64 and ARM64. This new specialized compiler maps each local gate tensor directly into MPS/TT cores. It does not construct the global dense truth tensor. The first two input bits are grouped into one size-4 physical mode; later inputs and the output remain binary modes.

| Input width | Dense truth elements | Direct TT elements | Storage ratio | Dense pipeline x86 | Direct TT x86 | Dense pipeline ARM | Direct TT ARM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 28 | 1.14x | 0.164 ms | 0.055 ms | 0.096 ms | 0.033 ms |
| 8 | 512 | 60 | 8.53x | 0.717 ms | 0.112 ms | 0.410 ms | 0.062 ms |
| 12 | 8,192 | 92 | 89.04x | 1.551 ms | 0.119 ms | 1.258 ms | 0.095 ms |
| 16 | 131,072 | 124 | 1,057.03x | 3.953 ms | 0.162 ms | 3.187 ms | 0.132 ms |
| 20 | 2,097,152 | 156 | 13,443.28x | 15.334 ms | 0.201 ms | 12.323 ms | 0.166 ms |

All direct TT representations had maximum bond dimension 2. At width 20, the compact representation contains 156 elements instead of a 2,097,152-element dense truth tensor. Construction of the TT representation was about 76x faster on x86-64 and 74x on ARM64 than building the dense MFTN truth tensor in this experiment.

Correctness coverage: unit tests exhaustively compare small chains (2–8 inputs) against both dense MFTN contraction and the independent scalar evaluator. The benchmark additionally checked 128 sampled assignments at each tested width, including 16 and 20.

This is a specialized result for strict linear gate chains, not arbitrary circuit graphs. The timing compares construction of two different representations of the same function; it is not a general compute-throughput claim. The next step is to extend direct TT compilation to tree-shaped circuits and then broader low-treewidth graphs, while preserving exact semantics.


### Balanced-tree model-counting check

The expanded model-count benchmark in workflow run [#53093243847](https://github.com/pirateal/MatrixFlow/actions/runs/53093243847) also tested balanced binary trees, not just chains. At 16 inputs and 15 gates, tensor contraction returned the exact count (41,728 satisfying assignments out of 65,536) with a peak intermediate estimate of 8 elements. It took 14.43 ms on ARM64 and 19.28 ms on x86-64, compared with 586.95 ms and 663.86 ms for the Python scalar enumerator. Small widths remained slower due to contraction setup overhead.

This supports the early hypothesis that bounded-width tree structures can be counted without enumerating all input assignments. It is still a small circuit experiment, not evidence for arbitrary #SAT instances.


## CNF #SAT prototype (2027-01-01)

Workflow run [#53093436742](https://github.com/pirateal/MatrixFlow/actions/runs/53093436742) passed exact CNF counts against brute-force enumeration on x86-64 and ARM64. The benchmark uses a structured low-width 3-CNF chain (two clauses per three-variable window).

| Variables | Clauses | Satisfying assignments | Tensor x86 | Scalar x86 | Tensor ARM | Scalar ARM | Peak elements |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 9 / 16 | 1.233 ms | 0.070 ms | 0.613 ms | 0.038 ms | 16 |
| 8 | 12 | 56 / 256 | 9.743 ms | 1.336 ms | 7.584 ms | 1.090 ms | 64 |
| 12 | 20 | 378 / 4,096 | 37.843 ms | 25.311 ms | 29.435 ms | 20.577 ms | 64 |
| 16 | 28 | 2,585 / 65,536 | 95.121 ms | 427.168 ms | 75.270 ms | 348.384 ms | 64 |

The tensor-network path is slower for small cases, reaches parity around 12 variables, and is about 4.5–4.6x faster than this Python brute-force reference at 16 variables. Its peak intermediate estimate stays at 64 elements across the larger cases in this low-width family.

The compiler uses a Z-spider per variable to enforce equality among all clause occurrences. This is exact CNF model counting, but the benchmark is deliberately structured and low-treewidth. Random or dense high-treewidth CNF can create much larger intermediates; this is not a claim of superiority to optimized SAT/#SAT solvers. The next work is to test varied clause graphs and improve contraction ordering before scaling the formula sizes.


## Direct TT model counting on gate chains (2027-01-01)

Workflow run [#53094212798](https://github.com/pirateal/MatrixFlow/actions/runs/53094212798) compared three exact paths for the same chain circuit: direct TT physical-mode contraction, generic MFTN network planning/contraction, and scalar assignment enumeration.

| Input width | Precompiled TT x86 | Chain DP x86 | Generic TN x86 | Scalar x86 | Precompiled TT ARM | Chain DP ARM | Generic TN ARM | Scalar ARM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.025 ms | 0.014 ms | 0.773 ms | 0.081 ms | 0.008 ms | 0.005 ms | 0.254 ms | 0.031 ms |
| 8 | 0.052 ms | 0.027 ms | 4.101 ms | 2.228 ms | 0.017 ms | 0.009 ms | 1.349 ms | 0.863 ms |
| 12 | 0.051 ms | 0.025 ms | 8.285 ms | 33.060 ms | 0.025 ms | 0.013 ms | 4.225 ms | 19.631 ms |
| 16 | 0.068 ms | 0.034 ms | 18.768 ms | 665.504 ms | 0.034 ms | 0.017 ms | 9.559 ms | 400.157 ms |

At width 16, precompiled TT contraction was about 275x faster than generic tensor-network contraction and roughly 9,700x faster than the Python scalar enumerator on x86-64. The chain-specific two-state DP was faster still. Counts matched exactly across all four paths. The TT query path operates on already compiled cores; compile-plus-count cost is measured separately and remains higher.

This is a specialized linear-chain result, not a general Boolean-network claim. The direct TT compiler checks the supported chain topology. The chain DP should remain the fastest path for strict chains; TT is the reusable representation to extend toward tree and low-treewidth shapes.


## General reconvergent graph inference (2027-01-01)

The general-graph backend in `graph_inference.py` reuses the Boolean circuit compiler and explicit COPY tensors, then performs exact sum-product variable elimination with a deterministic min-fill / estimated-table-size heuristic. Selected local factors are multiplied and each eliminated Boolean wire is summed immediately. Unspecified outputs are marginalized, and unconstrained primary inputs contribute a factor of two. Counts use exact uint64 arithmetic through 63 primary inputs and Python arbitrary-precision integers above that.

Before elimination, a deterministic constraint-propagation pass works backward from fixed outputs and forward through gates. It handles AND, OR, XOR, NAND, NOT and COPY semantics, slices any wires proven fixed, and detects inconsistent output conditions. This removes known accumulator and gate-output variables before graph ordering. The engine reports the number of propagated wires, induced width, peak intermediate elements and elimination order. A configurable intermediate limit (default 1,048,576 elements) prevents unsafe allocations; callers can set another positive limit or explicitly pass `None` to disable the guard.

Workflow run [#53099413945](https://github.com/pirateal/MatrixFlow/actions/runs/53099413945) passed the full test suite and extended benchmarks on x86-64 and ARM64. Tests compare reconvergent graph counts against independent scalar enumeration, verify output marginalization and unconstrained-input multiplicity, compare the einsum product with an explicit indexed oracle, exercise the 63/64-input arithmetic boundary, verify incremental min-fill updates against a rebuild oracle, and check propagation plus resource-cap behaviour.

### Reconvergent ladder benchmark

The benchmark uses a repeated two-branch split-and-recombine pattern (COPY, AND/XOR branches, OR reconvergence). Its induced width stays at 3 and the peak intermediate table stays at 16 elements as the network grows. All counts matched brute force through 16 inputs.

| Inputs | Gates | Induced width | Peak elements | x86-64 inference | ARM64 inference |
|---:|---:|---:|---:|---:|---:|
| 4 | 15 | 3 | 16 | 1.302 ms | 0.874 ms |
| 8 | 35 | 3 | 16 | 4.739 ms | 3.230 ms |
| 12 | 55 | 3 | 16 | 10.456 ms | 7.136 ms |
| 16 | 75 | 3 | 16 | 13.827 ms | 12.598 ms |
| 24 | 115 | 3 | 16 | 27.789 ms | 27.965 ms |
| 32 | 155 | 3 | 16 | 49.071 ms | 49.563 ms |
| 64 | 315 | 3 | 16 | 205.355 ms | 199.528 ms |

At 64 inputs, the exact output-one count is 18,446,744,073,709,551,615 (2^64−1), handled through the arbitrary-precision path. At 16 inputs, inference took 13.83 ms x86-64 and 12.60 ms ARM64, versus 1,958.23 ms and 2,046.41 ms for the independent Python scalar enumerator. At 4 inputs the tensor-network setup overhead is still higher than direct enumeration; the crossover is workload-dependent. These are comparisons against a Python reference, not native optimized C.

### Controlled high-treewidth graph benchmark

A second family builds a complete pairwise interaction graph: every pair of primary inputs feeds an OR gate, and all pair results are AND-reduced to one output. Explicit COPY trees provide per-edge fan-out. The output is true exactly when at most one primary input is zero, giving the closed-form model count (n+1). The runner checks that count against brute force for every tested size.

Constraint propagation makes a large difference here: it pushes the fixed final AND output back through the reduction chain, fixes each pair-output wire, and removes the accumulator chain before variable elimination. This drops the eight-input example from induced width 18 / 524,288 peak elements in the unpropagated experiment to width 11 / 4,096 elements.

| Inputs | Gates | Propagated wires | Induced width | Peak elements | x86-64 inference | ARM64 inference |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 8 | 4 | 2 | 8 | 0.411 ms | 0.274 ms |
| 4 | 19 | 10 | 4 | 32 | 1.690 ms | 0.787 ms |
| 5 | 34 | 18 | 5 | 64 | 3.902 ms | 1.761 ms |
| 6 | 53 | 28 | 8 | 512 | 4.564 ms | 3.662 ms |
| 7 | 76 | 40 | 9 | 1,024 | 8.402 ms | 6.967 ms |
| 8 | 103 | 54 | 11 | 4,096 | 14.799 ms | 12.372 ms |
| 10 | 169 | 88 | 14 | 32,768 | 40.882 ms | 34.025 ms |
| 12 | 251 | 130 | 19 | 1,048,576 | 108.426 ms | 90.928 ms |
| 13 | 298 | 154 | 18 | 524,288 | 129.107 ms | 109.754 ms |
| 14 | 349 | — | — | 2,097,152 requested | capped | capped |

At 12 inputs the exact count is 13; the largest intermediate reaches the configured one-million-element limit but remains within it. The 10-, 12- and 13-input cases are faster than the independent Python scalar reference where measured; smaller cases still lose to enumeration. At 14 inputs the planner predicted a 2,097,152-element intermediate and stopped before allocating it, on both architectures. The guard therefore prevents a high-treewidth contraction from exhausting runner memory while preserving exact results for cases within the configured budget.

The key result is that input count alone does not predict cost: the 64-input ladder stays at width 3 and 16 peak elements, while this complete-pair family reaches width 19 with only 12 inputs. The exact backend is useful on low-width and some medium-width structures, but high-treewidth circuits remain exponentially expensive. This is why MatrixFlow needs graph-aware ordering, propagation, induced-width reporting and hard memory budgets before larger arbitrary circuits are attempted.

## Direct tree tensor-network execution (2027-01-01)

A new exact tree backend compiles fan-out-free binary Boolean expression trees into a recursive network of local 2×2×2 gate tensors. Unlike the dense MFTN truth-table path, it does not construct a tensor with one physical axis per input assignment. Each leaf sends the exact count vector [1, 1]; each gate contracts its local truth tensor against the two child messages and returns a two-entry output-state count. Python integers preserve arbitrary-precision model counts.

The compiler deliberately accepts a strict tree only: each declared input is used once, each internal gate output has one parent, and the root output is unique. It rejects implicit fan-out, shared subexpressions, cycles, disconnected gates and undefined wires. Those cases need explicit COPY/spider semantics or a broader graph algorithm and are not silently coerced into a tree.

The representation stores eight local truth-tensor entries per binary gate and performs bottom-up model counting in O(number of gates) time and O(tree depth) recursive message state. This is an exact #model-counting path for tree circuits, not a general-purpose arbitrary-network TTN optimizer. Exhaustive tests compare balanced trees through eight inputs and an unbalanced tree against the exact assignment evaluator. Workflow run [#53095431456](https://github.com/pirateal/MatrixFlow/actions/runs/53095431456) passed on both x86-64 and ARM64; every benchmark count matched brute force through 16 inputs, and larger trees were counted without enumerating their full assignment spaces.

| Inputs | Gates | Local tensor elements | Count x86-64 | Count ARM64 |
|---:|---:|---:|---:|---:|
| 16 | 15 | 120 | 0.0459 ms | 0.0386 ms |
| 32 | 31 | 248 | 0.0631 ms | 0.0791 ms |
| 64 | 63 | 504 | 0.1213 ms | 0.1603 ms |
| 128 | 127 | 1,016 | 0.2392 ms | 0.3257 ms |
| 256 | 255 | 2,040 | 0.4720 ms | 0.6470 ms |
| 512 | 511 | 4,088 | 0.9448 ms | 1.2927 ms |
| 1,024 | 1,023 | 8,184 | 1.9047 ms | 2.6048 ms |

The 1,024-input result is an exact count with arbitrary-precision integers; no (2^{1024})-assignment enumeration or dense global truth tensor was constructed. Compile time at 1,024 inputs was 27.43 ms x86-64 and 31.33 ms ARM64. At 16 inputs, the independent assignment-by-assignment Python reference took 375.76 ms x86-64 and 537.23 ms ARM64, compared with 0.0459 ms and 0.0386 ms for the tree-message count. This is a comparison with a Python reference, not an optimized native solver. The local tensor storage grows linearly with gate count.



## Arbitrary-precision chain scaling (2027-01-01)

Workflow run [#53094212798](https://github.com/pirateal/MatrixFlow/actions/runs/53094212798) verified exact TT-chain counts through 256 Boolean inputs, beyond the 64-bit integer range.

| Inputs | Gates | TT storage elements | Count bit length | Precompiled TT x86 | Chain DP x86 | TT compile + count x86 | Precompiled TT ARM | Chain DP ARM | TT compile + count ARM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 15 | 124 | 16 | 0.108 ms | 0.050 ms | 0.250 ms | 0.035 ms | 0.018 ms | 0.080 ms |
| 32 | 31 | 252 | 32 | 0.257 ms | 0.131 ms | 0.512 ms | 0.070 ms | 0.038 ms | 0.165 ms |
| 64 | 63 | 508 | 64 | 0.470 ms | 0.248 ms | 1.061 ms | 0.142 ms | 0.088 ms | 0.346 ms |
| 128 | 127 | 1,020 | 128 | 1.344 ms | 0.627 ms | 2.324 ms | 0.291 ms | 0.223 ms | 0.735 ms |
| 256 | 255 | 2,044 | 256 | 1.141 ms | 1.178 ms | 3.123 ms | 0.592 ms | 0.652 ms | 1.694 ms |

The dense truth tensor would require 2^(input width + 1) elements; at 256 inputs that is 2^257 elements. The direct TT chain representation stores 8n-4 elements with bond dimension 2, and the model count uses Python arbitrary-precision integers so no count overflow occurs.

The benchmark includes a production two-state chain DP as well as an independent reference recurrence. The DP is faster than TT at smaller widths; at 256 inputs, precompiled TT contraction and the production DP are close. Compile-plus-count is slower because it must build the representation first. For a strict chain, retain the DP fast path; TT supplies a reusable compact MPS representation for extension to less trivial low-width networks.
