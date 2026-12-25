# Overlapping Cube Experiment — TODO

## v1 implemented
- [x] Separate physical bit capacity from address views.
- [x] Packed 64³ FP4 cube (128 KiB).
- [x] Enumerate and exhaustively verify all 48 rigid axis-aligned orientations.
- [x] Extract four FP4 bit planes from the same backing storage.
- [x] Verify hierarchical 8³ macro plus 8³ local decomposition.
- [x] GitHub Ubuntu CPU validation.

## v2 sparse relationship overlay
- [x] Define a 40-bit logical edge: source 18 + relation 4 + destination 18.
- [x] Allow one physical cell to participate in multiple relation types.
- [x] Compare full-scan reference with sorted-prefix range lookup.
- [x] Verify duplicate suppression and exact coordinate round trips.
- [x] Calculate dense adjacency storage cost (16 relation planes).
- [x] Add deterministic CPU benchmark; timings are descriptive only.

## Next experiments
- [ ] Compare row-major, tiled, and transformed access for real bit-plane operations.
- [ ] Add an explicit costed per-source index and measure lookup savings versus index bits.
- [ ] Test composed relations (A→B→C) and quantify traversal work.
- [ ] Explore non-bijective projections and measure collisions/reconstruction ambiguity.
- [ ] Prototype RTL address transforms and relation-bank lookup; synthesize generic resources.
- [ ] Explore 2D/3D/4D/6D factorisations over the common packed substrate.
