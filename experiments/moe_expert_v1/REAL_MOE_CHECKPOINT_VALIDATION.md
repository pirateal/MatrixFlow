# Real MoE Checkpoint Validation — Preparation and Current Status

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Target checkpoint:** [FlameF0X/TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained)  
**License stated by model card:** MIT

## Why this checkpoint

The public model card describes a 99.8M-parameter Mixtral-style sparse MoE with 10 layers, hidden width 384, intermediate width 768, eight local experts, and top-2 routing. The repository exposes a 399 MB FP32 safetensors file. Its config specifies `MixtralForCausalLM`, `num_hidden_layers=10`, `num_local_experts=8`, `num_experts_per_tok=2`, and vocabulary size 32,000.

This is a manageable learned checkpoint for a first real-weight experiment. It is more informative than a randomly initialized tiny model.

## What was implemented and tested

- A lazy safetensors scanner for Mixtral expert projection keys `w1`, `w2`, and `w3`.
- Balanced factorization of matrix dimensions into three axes each.
- An order-preserving mapping from `[out,in]` to MatrixFlow's interleaved six-axis layout `[O0,I0,O1,I1,O2,I2]`.
- A CPU benchmark harness that compares dense FP32 projection with six-axis CP projection for selected experts.
- Four unit tests covering dimension factorization, exact matrix/tensor layout round-trips, dimensions, and invalid inputs.

## Execution status — important distinction

The generated Safetensors fixtures and parser/layout tests passed. In addition, GitHub Actions successfully downloaded the actual 399 MB checkpoint and analysed two real expert tensors for each of `w1`, `w2`, and `w3` in layer 0.

The first rank-4 six-axis CP experiment produced approximately 99.9% weight reconstruction error and was slower than dense FP32 on the CPU reference. This is a negative result: the extreme storage reduction discarded nearly all useful matrix information. Full measurements and the next rank/factorization experiments are recorded in [REAL_TINYMOE_LAYER0_CP_RESULTS_2026-12-24.md](REAL_TINYMOE_LAYER0_CP_RESULTS_2026-12-24.md).

The checkpoint's weights are now genuinely evaluated, but the experiment still uses Gaussian activation probes. No real hidden-state calibration, end-to-end output-quality test, perplexity result, or acceleration claim has been made.

## Reproduce on a machine with internet access

Install dependencies:

```bash
python -m pip install numpy safetensors huggingface_hub
```

Download the checkpoint:

```bash
hf download FlameF0X/TinyMoE-100m-2x8-retrained model.safetensors --local-dir ./tinymoe-checkpoint
```

Copy `six_axis_braid.py` and `analyze_real_moe_checkpoint.py` into the same directory, then run:

```bash
OPENBLAS_NUM_THREADS=1 python analyze_real_moe_checkpoint.py --checkpoint ./tinymoe-checkpoint/model.safetensors --layer 0 --projection w1 --max-experts 2 --rank 4 --iterations 30 --output real_moe_cp_report.json
```

The first pass uses Gaussian input probes. These measure a mathematical projection error but are not a substitute for captured activations from the actual model. A follow-on experiment must hook the expert inputs during real token inference and use those activations for calibration and residual selection.

## Next gates

1. Run the harness against the actual checkpoint and inspect key naming/layout before scaling up.
2. Repeat for `w1`, `w2`, and `w3`, then several layers and experts.
3. Capture routed expert inputs from model inference and replace Gaussian probes with true activation samples.
4. Compare CP-only, CP plus sparse residual, and dense fallback at equal byte budgets.
5. Check output/logit deviation and perplexity on a held-out text set before claiming model-quality preservation.
6. Only after correctness and accuracy are established, optimize the CPU path and design a fused CUDA kernel.

No acceleration, task-quality preservation, or universal compression claim is made by this preparation step.


## Additional Safetensors integration validation

A generated, disposable Safetensors fixture now exercises the ingestion path end-to-end:
- six Mixtral-style expert keys across two experts and three projections;
- key discovery and lazy tensor reads;
- exact six-axis matrix layout round-trips at representative dimensions;
- CP fitting and dense-versus-factorized projection metrics on fixture tensors.

The integration suite contains three tests and passes in the isolated CPU container.
Together with the five parser/layout unit tests, this is eight harness tests.
The fixture tensors are randomly generated solely to test file handling; they are
not a substitute for the pretrained checkpoint. The 399 MB Hugging Face file
download was attempted again and failed because this runtime cannot resolve the
external host. The pretrained-weight experiment therefore remains pending.
