# Pass 27 — Generation-Stamped Sparse Indexing for the 4D FP4 Lattice

## Objective

Pass25 uses an `unordered_map` to resolve deviation tiles and an `unordered_set` to deduplicate each iteration's candidate frontier. Those general-purpose hash containers add allocation, hashing, pointer chasing, and metadata overhead.

Pass27 keeps the same exact sparse-deviation algorithm but replaces both containers with dense arrays and generation stamps:

- a tile-to-deviation-slot array resolves overlay reads in O(1);
- a generation array marks which slots are valid in the current iteration;
- a separate generation array deduplicates candidate tile IDs without clearing an O(tile-count) bitmap;
- candidate and deviation payloads remain compact vectors.

The generation counter advances per iteration. Stale entries are ignored unless their generation matches the current epoch. Counter wrap is handled by clearing the generation array and restarting at epoch one.

## Correctness

The engine uses the same background trajectory, input perturbations, GF(16) coefficients, nonlinear update, dependency frontier, and exact comparison as Pass25. It checks:

1. Pass25's hash-based result against full perturbed recomputation;
2. Pass27's generation-stamped result against full perturbed recomputation;
3. Pass27's result against Pass25's result.

The Python test exercises multiple changed-input densities. The CI benchmark sweeps 1, 8, 32, 64, 128, and 256 changed tiles on a 12×12×12×12 tile grid, with eight iterations and seven timing repeats. All exactness checks passed.

## Measurements

Successful GitHub Actions run: https://github.com/actions/runs/51564407782

Same-process medians, milliseconds. Every row required exact output equality before timing.

| Changed input tiles | Peak deviation tiles | Pass25 hash containers | Pass27 generation stamps | Pass25 / Pass27 |
|---:|---:|---:|---:|---:|
| 1 | 365 | 9.826830 | 6.834704 | 1.438× |
| 8 | 2,612 | 71.937175 | 45.899670 | 1.567× |
| 32 | 7,546 | 192.474875 | 135.885944 | 1.416× |
| 64 | 12,148 | 282.831075 | 217.836454 | 1.298× |
| 128 | 20,254 | 445.095636 | 365.901880 | 1.216× |
| 256 | 20,733 | 478.606813 | 402.520483 | 1.189× |

Generation-stamped indexing was faster at every tested density, by approximately 19% to 36% in elapsed time (1.19× to 1.57× throughput ratio). The advantage narrows as the deviation set approaches the full 20,736-tile lattice. This is a measured improvement for this implementation and workload, not a universal speedup claim.

## Interpretation and limits

The common background trajectory is precomputed outside the sparse update timing, exactly as in Pass25. This isolates sparse-frontier data-structure cost; it is not a cold-start end-to-end comparison. The dense generation arrays consume memory proportional to tile count: the overlay uses a 32-bit generation plus a 32-bit slot per tile, and candidate marking uses a separate 32-bit generation per tile. Deviation and candidate payloads remain compact vectors.

The result supports replacing hash containers in this sparse lattice path. It does not show that sparse propagation beats a full update at high deviation density; at 256 changed inputs, almost every tile becomes a deviation. A later adaptive implementation should compare sparse and dense execution and switch when sparse bookkeeping ceases to pay.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_generation_stamped_sparse_4d.cpp -o fp4_generation_stamped_sparse_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_generation_stamped_sparse_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --repeats 7
done
```
