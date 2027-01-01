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
