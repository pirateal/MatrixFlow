# Overlapping Cube Experiment — TODO

## v1 implemented
- [x] Define physical bit capacity separately from number of address views.
- [x] Model a packed 64³ FP4 cube (128 KiB).
- [x] Enumerate all 48 rigid axis-aligned cube orientations.
- [x] Verify coordinate bijection and inverse transforms exhaustively.
- [x] Extract four FP4 bit planes from the same backing storage.
- [x] Verify 8³ macro-coordinate plus 8³ local-coordinate decomposition.
- [x] Add GitHub Ubuntu CPU validation workflow.

## Next experiments
- [ ] Benchmark row-major versus tiled versus transformed coordinate access.
- [ ] Model overlapping relation overlays and charge exact metadata bits per edge.
- [ ] Compare sparse edge lists, dense adjacency planes, and computed coordinate transforms.
- [ ] Add deliberate non-bijective projections; count collisions and reconstruction ambiguity.
- [ ] Explore whether a query can traverse one view to another with less work than baseline indexing.
- [ ] Prototype RTL address transforms and measure synthesis resources; no physical claims from Python timing.
- [ ] Explore 2D/3D/4D/6D factorisations with a common packed substrate.
