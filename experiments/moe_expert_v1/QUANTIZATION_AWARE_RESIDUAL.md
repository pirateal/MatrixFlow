# Quantisation-aware residual utility

Activation-aware scoring estimates the output energy of the floating residual
tile. This follow-up scores the *actual signed-INT4 tile* and estimates the
benefit of retaining it instead of omitting it:

    utility(R, Q, x) = ||R x||² - ||(R - Q) x||²

where Q is the dequantised packed INT4 representation produced by the same
packing routine used for inference. The score is averaged over calibration
samples, optionally weighted and optionally conditioned on expert identity.

This is closer to the real sparse-storage decision: a tile should be retained
when its quantised version reduces expected output error. A tile that is large
but quantises poorly can receive a low or even negative score.

CPU reference only. This score remains a local, additive approximation. It
does not model interactions/cancellation between residual tiles, downstream
transformer layers, router changes, or final logit/KL divergence. Those need
real model calibration and end-to-end evaluation.

Run:
    python -m unittest -v test_quantization_aware_residual.py
