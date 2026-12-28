# MatrixFlow FP4 SIMD Across Independent Tiles — 2026-12-28

## Purpose

The prior mixed TCG-like benchmark showed that persistent bit-sliced execution did not consistently beat scalar C. The next hypothesis is to vectorize **across independent tiles**, not across the serial carry dependency inside one 64-bit word.

## Layout and execution

- A tile contains 64 bit planes; each plane stores one 64-bit guest-word bit across 64 guest lanes.
- The outer tile dimension is plane-major: `plane[bit][tile]`.
- On x86-64, a 256-bit vector holds four independent tile values.
- On AArch64, a 128-bit vector holds two independent tile values.
- Carry propagation remains serial across the 64 significance planes, but each vector lane has its own independent carry state. This preserves the per-tile arithmetic dependency while processing several tiles at once.
- The scalar reference executes the same recurrent mixed block for every guest lane.
- Timings include the plane-major pack/layout conversion. Results separately expose pack, kernel, and total FP4 time.

## Workload

The recurrent block performs add, xor, shift, unsigned compare, select, add, xor, subtract, OR, AND, shift, inequality, select, and add. Profiles are deliberately compact: 1 vector group, 16 tiles, and 128 tiles. The single-group profile establishes the vector-width baseline; larger profiles test scaling.

## Correctness gate

Each profile must produce identical end-state checksums for the vector FP4 path and scalar reference. The GitHub Actions workflow runs on Ubuntu x86-64 and ARM64, records CPU details, compiles with warnings as errors, and uploads raw logs.

## Interpretation limits

This is a CPU software experiment using compiler vector types; it is not physical programmable logic and does not imply cache reconfiguration. The x86 path uses four 64-bit vector lanes (256-bit width); the AArch64 path uses two (128-bit width). Compiler output must be inspected before claiming a specific instruction set was emitted. No speedup is claimed until workflow measurements complete. The first profile is vector-width aligned; the 16- and 128-tile profiles also exercise multiple groups.
