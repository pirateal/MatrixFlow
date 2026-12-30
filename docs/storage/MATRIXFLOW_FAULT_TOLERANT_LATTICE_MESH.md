# MatrixFlow Fault-Tolerant Lattice Mesh — Stage 1E

## Purpose

Extend the 2×2 pair-cube reconstruction prototype with explicit route redundancy and standby recovery. Preserve exact 64-bit output for every one of the 256 eight-bit requests when a single ring link fails, a pair-cube fails, or one of each fails together.

## Topology

Four pair-cubes occupy the corners of a 2×2 logical mesh. The links form a square ring:

- top: cube 0 ↔ cube 1
- right: cube 1 ↔ cube 3
- bottom: cube 2 ↔ cube 3
- left: cube 0 ↔ cube 2

Removing any one ring link leaves a three-edge spanning tree. The controller selects one of four spanning trees, each omitting a different link. A tree reduction sends three partial XOR aggregates and reconstructs the same 64-bit result.

## Cube failure and standby

Each pair-cube computes the XOR contribution of two basis lattices selected by its two request bits. If a pair-cube is marked failed, its standby path recomputes that contribution from the shared 64-byte basis. The model counts one standby recomputation per failed pair-cube. The prototype deliberately does not claim persistent replica placement, independent power/network domains, or physical failover.

## Validation

The exhaustive test evaluates all 256 requests across:
- no fault;
- each of four single-cube failures;
- each of four single-link failures;
- all 16 combinations of one cube failure plus one link failure.

That is 6,400 request/scenario executions. It also checks that the model rejects link-failure combinations that disconnect the square ring and rejects invalid request/failure identifiers. The x86-64 and ARM64 reports must match exactly, including the output digest.

## Accounting and limits

- Shared basis state: 64 bytes.
- Four candidate spanning trees.
- Three logical link transmissions per successful tree reduction.
- At most one standby recomputation in the tested cube-failure scenarios.
- The 8-bit request still selects only one of 256 structured outputs in an 8-dimensional GF(2) family. It does not encode arbitrary 64-bit matrices.
- This is a deterministic logical topology simulation. It does not measure physical network latency, throughput, cache traffic, failure detection time, or real hardware redundancy. Those require a later distributed-worker experiment.

## Files

- `experiments/reversible_storage/fault_tolerant_lattice_mesh.py`
- `experiments/reversible_storage/test_fault_tolerant_lattice_mesh.py`
- `experiments/reversible_storage/compare_fault_tolerant_lattice_mesh.py`
