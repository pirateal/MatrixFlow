# Weight-aware token-adaptive lattice

## Idea

The activation-only selector ranks input cell c by

`A_c(x) = ||x_c||_2^2`.

That can make a poor decision: a high-energy input cell connected to tiny
weights may matter less to the projection than a lower-energy cell connected
to large weights.

For a fixed projection W, precompute one static descriptor per input cell:

`G_c = ||W[:, c]||_F^2`

and rank each token by

`S_c(x) = A_c(x) G_c`.

The metadata is one scalar per input cell and is reused across tokens. The
selected cells are then gathered and multiplied as in the activation-only
reference. This adds no learned parameters and is compatible with the
multidimensional input-cell partition already used by MatrixFlow.

## What this score means

For a random isotropic output-direction approximation, the product is a cheap
proxy for expected output contribution. It is not the exact value
`||W[:,c] x_c||^2`: it ignores signs, correlations between input features,
and cancellation between cells. A calibrated covariance-aware score may be
better, and should be tested against this baseline.

## Files and commands

From this directory:

```bat
python -m unittest -v test_weight_aware_lattice.py
python benchmark_weight_aware_lattice.py --batch 16 --out 512 --in-features 1024 --tile-in 32 --active-fraction 0.25
```

## Interpretation

- `mac_fraction` reports arithmetic count only.
- The metadata costs one floating-point scalar per input cell, amortized over
  every token using the same weight matrix.
- The Python implementation gathers selected columns and is a correctness
  reference, not a fast CPU kernel.
- Random Gaussian weights are a neutral control, not representative evidence
  for a trained transformer expert.
- A real evaluation must use captured OLMoE expert activations and compare
  output error, downstream gate/up/SiLU/down error, and ultimately model
  logits/perplexity at equal MAC budgets.
- CUDA acceleration requires a kernel that reads selected cells directly;
  the CPU CI runner cannot validate runtime CUDA performance.

## Hardware direction

Store cell weights in a cell-major layout so the selector's cell IDs map to
contiguous tiles. Precompute `G_c` when loading an expert. For each token,
compute cell activation energy, multiply by `G_c`, select top-k, and issue
matrix products only for selected cells. Later experiments should compare
this norm score with a low-rank sketch of `W[:,c]x_c` and a calibration
covariance score.
