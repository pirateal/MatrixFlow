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
- Specify Boolean/phase-free generator semantics and rewrite preconditions.
- Start with local, semantics-preserving simplifications (COPY fusion, NOT propagation, constant propagation).
- Do not call the initial rules a complete ZH-calculus implementation.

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
