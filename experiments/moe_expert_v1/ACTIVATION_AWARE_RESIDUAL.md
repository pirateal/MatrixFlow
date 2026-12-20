# Activation-aware sparse residual field

The previous sparse residual selector ranks blocks by coefficient Frobenius
norm. This experiment instead estimates expected output correction energy:

    score[e,r,c] = mean_x || R[e,r,c] x[c] ||_2^2

The residual field has expert, output-cell and input-cell axes, with local
output/input coordinates inside each block. Calibration activations may be
shared across experts ([samples, hidden]) or expert-conditioned
([experts, samples, hidden]). Optional sample weights represent router
frequency or calibration importance.

A high-magnitude block can be irrelevant if its input cell is inactive. A
smaller block aligned with frequently active features may have greater effect
on inference. The selector keeps the highest-scoring blocks under a fixed
block budget and stores them as packed signed INT4 with per-row FP16 scales.

Run from this directory:

    python -m unittest -v test_activation_aware_residual.py
    python benchmark_activation_aware_residual.py

This is a CPU reference, not a speedup claim. The score is local block output
energy; it does not yet measure downstream logit/KL impact, cancellation among
blocks, or quantisation error in the selected INT4 correction. Real OLMoE
activations and router traces are required before judging model usefulness.

A GPU implementation should group coordinates by expert/output cell, reuse
input activation tiles, and fuse residual accumulation into the lattice base
output accumulator. The next refinement is a quantisation-aware score and a
calibration report measuring actual expert-output and logit error.
