# MatrixFlow Research Factory

CPU-first research workers for multidimensional MatrixFlow structures. The factory tests hypotheses rather than assuming holographic-style encoding, DNA-inspired encoding or matrix computation automatically improves density or speed.

| Worker | Initial experiment | Evidence |
|---|---|---|
| lattice | 64×64×64 FP4 cube | Exact nibble packing, capacity and digest |
| holographic | Distributed 3+1 XOR parity | Exact recovery after one shard erasure; redundancy cost |
| DNA | Four-symbol A/C/G/T encoding | Exact byte round-trip and symbol count |
| logic | FP4 truth tables and adder | Exhaustive 16×16 input checks |
| controller | MatrixLTO integration | Sequential write/read round-trip |

Install numpy and pytest, then run the test suite with python -m pytest MatrixFlowResearch/tests -q. Run a worker with python -m MatrixFlowResearch.run --experiment lattice. Worker names: lattice, holographic, dna, logic, controller. Aggregate reports with python MatrixFlowResearch/aggregate.py results.

## Interpretation

- A 64³ cube has 262,144 four-bit cells: 1,048,576 raw bits, or 128 KiB packed before metadata. The initial NumPy array uses one byte per cell internally; the packed representation uses two FP4 values per byte.
- Four DNA symbols per byte are an alternative alphabet representation, not compression: four 2-bit symbols still represent eight bits.
- Three data shards plus one XOR parity shard use 4/3 physical overhead and recover one erased shard. This is conventional erasure coding, not yet holographic storage.
- Correctness does not establish a speed or density advantage. Compare against byte arrays, NumPy arrays and ordinary files.
- Software emulation does not establish optical holography, biological DNA storage, FPGA timing closure or physical hardware feasibility.


## Parallel CPU batch campaign

The `.github/workflows/matrixflow-cpu-batch-research.yml` workflow runs a deterministic batch campaign on GitHub-hosted CPU runners. It is manually dispatchable and scheduled every six hours. The campaign has four families, each split into four independent batches (16 jobs total, up to eight concurrent workers):

- **lattice** — FP4 nibble round-trips across 2D through 6D shapes, with exactness and packed-byte accounting.
- **fp4_logic** — disjoint portions of the complete 16×16 FP4 operand space, checking AND, OR, XOR, modulo-16 addition, and a nonlinear composition against independent scalar references.
- **nonlinear_tensor** — two-stage nonlinear maps over 4D 4×4×4×4 tensors, checked against scalar reference points.
- **feedback** — 4-bit nonlinear state-transition sweeps over all 16 initial states and 32 iterations per rule.

Every worker writes a JSON evidence report. The aggregator requires all 16 expected batch IDs, checks every result is exact, and writes `cpu-batch-summary.json`. Artifacts are retained for inspection. The campaign reports CPU software-reference correctness and elapsed time; it does not claim a hardware speedup or prove that these transforms outperform conventional implementations.

Run one batch locally with:

```bash
python -m MatrixFlowResearch.cpu_batch --family nonlinear_tensor --batch-id 0 --batch-size 64
```

Aggregate a complete campaign's downloaded JSON reports with:

```bash
python -m MatrixFlowResearch.batch_aggregate combined-batches
```
