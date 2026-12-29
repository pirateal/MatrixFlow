# MatrixFlow parallel pair-cube topology — Stage 1C

Four pair-cubes each consume two selector bits concurrently. Their four 64-bit
partial states are combined in a balanced XOR merge tree (4 → 2 → 1).

- Four pair-cubes, two selector bits per cube.
- Each cube selects one of four combinations of its two shared basis masks.
- One parallel pair-cube layer plus two merge levels.
- All 256 requests are checked against the original basis reconstruction.
- Shared basis state remains 64 bytes; the direct output table is 2,048 bytes.
- Four 64-bit partial states account for 32 bytes of intermediate traffic per request.

The modeled dependency depth falls from eight serial decision layers to three
logical layers. This is not a measured hardware speedup: real latency depends
on placement, fan-out, memory hierarchy, and actual parallel execution.

The eight basis masks generate a 256-member GF(2) subspace of 64-bit outputs.
The request selects one preloaded structured output; it does not encode an
arbitrary 64-bit matrix. The basis state is shared information, not free
information.

Run test_parallel_pair_cube.py on x86-64 and ARM64; the workflow compares
deterministic reports.
