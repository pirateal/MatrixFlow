# Token-adaptive lattice execution (CPU reference)

This experiment adds an execution-policy axis to MatrixFlow: which input-cell
products execute for each token, rather than only how weights are represented.

For y = Wx, partition the input axis into cells of width t. Score cell c by
s_c(x) = sum(x_j squared) over the cell. Select the top k = ceil(f*C) cells
(at least min_active) and compute only those column blocks:

    y_hat = sum over selected cells c of W[:, c] x[c]

This is token-adaptive structured sparsity. The weights remain full precision;
there is no quantization or low-rank assumption. Different tokens can select
different lattice paths. Stable sorting makes ties deterministic.

## Run on CPU

    python -m pip install torch
    python -m unittest -v test_adaptive_lattice.py
    python benchmark_adaptive_lattice.py

## Interpretation and limitations

- At active fraction f, the reference executes approximately f of dense
  multiply-accumulates, before routing and gather overhead.
- It is approximate when cells are dropped. Activation energy is only a
  first-order salience proxy; a large weight block can amplify a small input.
- This is not yet a speed claim. The Python reference uses per-token gathers
  and small matrix products, which may be slower than dense BLAS on CPU.
- CUDA design target: one warp/block per token-output tile, with a cell-score
  and top-k stage fused with selected-cell accumulation. GPU tests must measure
  end-to-end latency, not MAC count alone.
- Serious validation requires calibration on actual OLMoE expert inputs and
  reporting output error, router changes, and downstream logit KL at equal
  compute budgets.
