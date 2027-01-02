# MatrixFlow HyperCloud Token-Speed Lab v2

This is a four-computer, CPU-only, single-request distributed inference experiment.
It uses the existing authenticated MatrixFlow TUN/WebSocket overlay and the
upstream llama.cpp RPC CPU backend. The RPC ports are bound only to private
overlay addresses; never expose the experimental RPC protocol publicly.

## Test matrix

1. Gemma 3 1B Q4_K_M: local CPU baseline versus four-computer RPC.
2. Qwen2.5 7B Q4_K_M: local CPU baseline versus four-computer RPC.
3. Qwen2.5 32B Q4_K_M: four-computer RPC-only capacity test. This quant is
   approximately 19.85 GB, deliberately larger than a 16 GB worker's RAM.

All model runs use identical prompt, context, generation length and thread
settings within each model. Reports include model SHA-256, hardware, device
discovery, prompt/decode rates and logs. A successful 32B load is a capacity
result, not evidence of faster token generation. A speedup is claimed only if
the same model's RPC decode rate exceeds its single-host CPU baseline.

## Interpretation

The previous scaling workflow ran four independent copies of a 0.5B model.
That measured aggregate replica throughput, not single-request distributed
inference. This lab explicitly uses one coordinator process and three remote
llama.cpp CPU RPC devices.

The previous four-node Gemma 3 RPC experiment was cancelled before completion.
This v2 run therefore re-establishes the benchmark rather than treating that
partial run as a result.

The RPC backend is an upstream proof-of-concept and is documented as fragile
and insecure. The experiment uses disposable hosted runners and an authenticated,
temporary private overlay only. No public RPC listener is permitted.

## Engine follow-up

After establishing a reproducible RPC baseline, evaluate alternatives such as
PRIMA.CPP (four-node CPU-oriented inference) and test whether its pipelined
partitioning/prefetch strategy reduces per-token latency. Do not combine results
from different engines or model quantizations into one speedup claim.
