# Pass 25 — Persistent Sparse Deviations on a Weighted 4D FP4 Lattice

## Objective

Pass24 still copied a complete background state into a candidate state at every iteration, then overwrote changed tiles. Pass25 removes that per-iteration full-state copy from the perturbed path.

The candidate is represented only as a sparse set of tiles that differ from the shared background trajectory. At each step, the engine recalculates the source tiles and the local dependants of currently differing tiles. Each recalculated tile is compared with the next background frame; equal tiles disappear from the deviation set.

## State model

Let B_t be the precomputed common trajectory and D_t the sparse mapping from tile IDs to replacement tile values. The candidate state is:

[
Q_t[i] =
\begin{cases}
D_t[i], & i \in \mathrm{keys}(D_t) \\
B_t[i], & \text{otherwise}
\end{cases}
]

For each step, the candidate set is the union of persistent changed-input source tiles and the current deviation tiles plus their eight reverse dependants. Each candidate tile is evaluated against the overlay Q_t. Its result is retained in D_(t+1) only if it differs from B_(t+1).

This is exact delta-state propagation, not approximate pruning.

## Memory accounting

The implementation reports:
- sparse deviation payload bytes (tile ID plus 64-byte tile payload);
- complete background trajectory bytes;
- peak and final deviation tile counts;
- sparse update time;
- final reconstruction time;
- end-to-end sparse update plus reconstruction time.

The sparse payload excludes allocator and hash-table overhead. The implementation uses a sparse hash index for tile lookups and a sparse candidate set; those metadata costs are not yet included in the payload number. The background trajectory is still fully materialized and stored. Therefore this experiment reduces candidate-state copying, not total system memory to O(changed tiles).

## Correctness and measurement

The C++ test checks exact reconstruction against full perturbed recomputation for several changed-input densities. The benchmark compares full recomputation with sparse update plus final reconstruction. Background generation is outside both timed regions and is explicitly reported as a precondition.

A positive speed ratio is not assumed. Sparse hash lookups, candidate-set construction, and final reconstruction can dominate at higher change density.

## Verified CI measurements

GitHub Actions run 167 passed all 26 repository tests, the Pass25 exactness test, and all four benchmark densities. The run used the hosted CPU runner, not the user's local PC.

Configuration: 12 tiles per axis (20,736 tiles; 1,327,104 FP4 nodes), eight iterations, five repeats. Medians:

| Changed input tiles | Peak/final deviations | Sparse payload | Sparse update | Reconstruct | Full recompute | Full / sparse E2E |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 365 | 24,820 B | 16.06 ms | 0.108 ms | 978.73 ms | 60.55× |
| 8 | 2,613 | 177,684 B | 118.55 ms | 0.360 ms | 978.73 ms | 8.23× |
| 64 | 12,146 | 825,928 B | 481.02 ms | 0.678 ms | 976.23 ms | 2.03× |
| 256 | 20,733 | 1,409,844 B | 825.40 ms | 0.130 ms | 977.58 ms | 1.18× |

All four outputs matched full recomputation exactly. The background trajectory occupied 11,943,936 bytes in every case and was precomputed outside the timed region. Sparse payload excludes hash-table and allocator overhead. The 256-source case makes almost every tile differ, so the sparse representation has little remaining advantage.

[GitHub Actions run 167](https://github.com/actions/runs/51562316367)

## Interpretation

Pass25 is a stronger model of MatrixFlow's intended structure: a large common field plus a sparse set of local deviations. The next meaningful engineering step is to measure the density crossover, account for hash/allocator overhead, and test a compact sorted-vector or direct-index representation. A later pass should checkpoint or recompute background frames to quantify the cost of maintaining the common trajectory itself.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_persistent_sparse_delta_4d.cpp -o fp4_persistent_sparse_delta_4d
for changed in 1 8 64 256; do
  ./fp4_persistent_sparse_delta_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --repeats 5
done
```
