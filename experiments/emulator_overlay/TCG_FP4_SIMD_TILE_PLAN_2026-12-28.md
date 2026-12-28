# MatrixFlow FP4 SIMD Across Independent Tiles — 2026-12-28

## Purpose

The mixed TCG-like benchmark showed that persistent bit-sliced execution did not consistently beat scalar C. This experiment tests the alternative of vectorizing **across independent tiles**, not across the serial carry dependency inside a word.

## Layout and execution

- A tile contains 64 bit planes; each plane stores a 64-bit mask for 64 independent guest lanes.
- The outer tile dimension is plane-major: `plane[bit][tile]`.
- Each tile's carry state is independent. The carry loop runs over bit significance, with tile as the inner loop; this makes the independent tile dimension available to compiler auto-vectorization.
- The x86-64 and AArch64 builds use `-O3 -march=native`; a GCC vectorization report is captured as an artifact.
- The scalar reference executes the same recurrent mixed block for every guest lane.
- Timings include plane-major pack/layout conversion and separately expose pack, kernel, and total FP4 time.

## Workload

The recurrent block performs add, xor, shift, unsigned compare, select, add, xor, subtract, OR, AND, shift, inequality, select, and add. Profiles are deliberately compact: 1, 16, and 128 tiles.

## Correctness gate

Each profile must produce identical end-state checksums for the plane-major FP4 path and scalar reference. GitHub Actions runs on Ubuntu x86-64 and ARM64, records CPU details, compiles with warnings as errors, captures the vectorization report, and uploads raw logs.

## Interpretation limits

This is CPU software using compiler auto-vectorization; it is not physical programmable logic and does not imply cache reconfiguration. The vectorization report is required before claiming the compiler emitted SIMD for a given loop. No speedup is claimed until measurements complete.
