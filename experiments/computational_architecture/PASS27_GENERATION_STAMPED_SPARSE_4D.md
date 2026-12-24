# Pass 27 — Generation-Stamped Sparse Indexing for the 4D FP4 Lattice

## Objective

Pass25 uses an `unordered_map` to resolve deviation tiles and an `unordered_set` to deduplicate each iteration's candidate frontier. Those general-purpose hash containers add allocation, hashing, pointer chasing, and metadata overhead.

Pass27 keeps the same exact sparse-deviation algorithm but replaces both containers with dense arrays and generation stamps:

- a tile-to-deviation-slot array resolves overlay reads in O(1);
- a generation array marks which slots are valid in the current iteration;
- a second generation array deduplicates candidate tile IDs without clearing an O(tile-count) bitmap;
- candidate and deviation payloads remain compact vectors.

The generation counter advances per iteration. Stale entries are ignored unless their generation matches the current epoch. Counter wrap is handled by clearing the generation array and restarting at epoch one.

## Correctness

The engine uses the same background trajectory, input perturbations, GF(16) coefficients, nonlinear update, dependency frontier, and exact comparison as Pass25. It checks:
1. Pass25's hash-based result against full perturbed recomputation;
2. Pass27's generation-stamped result against full perturbed recomputation;
3. Pass27's result against Pass25's result.

The Python test exercises multiple changed-input densities. The CI benchmark sweeps 1, 8, 32, 64, 128, and 256 changed tiles on a 12×12×12×12 tile grid, with eight iterations and seven timing repeats.

## What this pass does not claim

The common background trajectory is precomputed outside the sparse update timing, exactly as in Pass25. This isolates sparse-frontier data-structure cost; it is not a cold-start end-to-end comparison. The dense generation arrays consume memory proportional to tile count, and the reported timing does not include the background trajectory's cost.

## Measurements

GitHub Actions results will be added after the first successful run. The key comparison is the same-process median of Pass25's hash-container sparse update and Pass27's generation-stamped sparse update, with exact output equality required before timing.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_generation_stamped_sparse_4d.cpp -o fp4_generation_stamped_sparse_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_generation_stamped_sparse_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --repeats 7
done
```
