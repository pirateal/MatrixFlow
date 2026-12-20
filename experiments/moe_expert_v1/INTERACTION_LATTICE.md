# Low-rank interaction-aware lattice selection

## Why add interactions?

Activation energy and static weight energy score each input cell independently.
That misses an important property of a linear projection:

`y = W x = sum_c W_c x_c`

The output energy contains cross terms:

`||y||^2 = sum_c ||y_c||^2 + 2 sum_(c<d) <y_c,y_d>`

Cells can reinforce one another or cancel. A cell with a large individual
contribution may be a poor choice to retain if it points away from the total
output; a smaller cell can be more important to the final result.

## MatrixFlow experiment

The implementation builds a small projection `P` from output space into a
sketch space. For each input cell it precomputes the projected weight tile
`P W_c`. At runtime it estimates each cell contribution:

`z_c = P W_c x_c`

It then greedily selects the fixed number of cells that most reduce the
remaining sketch-space residual:

`r = sum_c z_c`

`gain(c) = ||r||^2 - ||r-z_c||^2 = 2 <z_c,r> - ||z_c||^2`

After each selection, the residual is updated. This automatically includes
reinforcement and cancellation with the cells not yet selected. The final
output is computed with the original, unprojected weights for selected cells.

## Multidimensional interpretation

Input features are partitioned into cells, but the same method can be extended
to a hierarchy: local FP4 nodes -> 2D tiles -> 3D lattice blocks -> expert
subspaces. A parent cell can carry a compact sketch of its descendants.
Selection can happen coarse-to-fine: choose promising parent regions, then
resolve child cells. This is the useful hardware hypothesis: metadata and
coarse routing reduce the amount of fine-grained arithmetic and data movement.

FP4 is a natural candidate for storing local values and compact residuals, but
this experiment currently uses FP32 for the sketch and exact selected-cell
reference. It does not yet demonstrate FP4 arithmetic or a speedup.

## Limits and next tests

- The sketch is approximate; projection dimension and calibration affect route
  quality. A fixed random projection is a baseline, not a trained optimum.
- The greedy search costs O(cells * sketch_dim * active_cells) per token.
- Precomputed projected weights cost sketch_dim * input_features values per
  projection. This may be too much metadata for small layers.
- Python loops and gathers are not a fast kernel. No wall-clock acceleration is
  claimed.
- The selector preserves a projected output, not necessarily downstream
  activations, router decisions, or model logits.
- Test on captured OLMoE expert activations and compare output error at equal
  MAC budgets before considering a fused CUDA implementation.

## Run

```bat
python -m unittest -v test_interaction_lattice.py
```
