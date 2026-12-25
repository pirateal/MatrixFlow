# Overlapping Cube Experiment — TODO

## v1 complete
- [x] Define physical bit capacity separately from number of address views.
- [x] Model a packed 64³ FP4 cube (128 KiB).
- [x] Enumerate all 48 rigid axis-aligned cube orientations.
- [x] Verify coordinate bijection and inverse transforms exhaustively.
- [x] Extract four FP4 bit planes from the same backing storage.
- [x] Verify 8³ macro-coordinate plus 8³ local-coordinate decomposition.
- [x] Add GitHub Ubuntu CPU validation workflow.
- [x] Add compact bit-plane extraction at four cells per byte.
- [x] Add exact bit-plane AND/XOR/OR operations and cellwise reference tests.
- [x] Verify source payloads are not mutated by derived plane operations.
- [x] Quantify collisions for a non-bijective projection that drops Z.

## Next experiments
- [ ] Benchmark row-major versus tiled versus transformed coordinate access.
- [ ] Compare bit-plane operations with scalar FP4 and packed-nibble baselines.
- [ ] Model overlapping relation overlays and charge exact metadata bits per edge.
- [ ] Compare sparse edge lists, dense adjacency planes, and computed coordinate transforms.
- [ ] Measure query traversal work across multiple views versus conventional indexing.
- [ ] Prototype RTL address transforms and bit-plane datapaths; measure synthesis resources.
- [ ] Explore 2D/3D/4D/6D factorisations over a common packed substrate.
