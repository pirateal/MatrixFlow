# MatrixFlow Unified Distributed AI Fabric

A CPU-first distributed AI fabric with replicated inference, dense-model partitioning
through existing engines, sequential pipeline execution, sparse expert dispatch and
explicit distributed model-weight placement. MatrixFlow owns discovery, scheduling,
routing and resource placement; established inference engines retain model semantics.

## Start

Set the same high-entropy key on every node (at least 24 characters). Keep ports on a
trusted private network; HMAC authenticates requests but does not encrypt them.

Controller:
\`\`\`bash
export MF_SHARED_KEY='replace-with-a-random-secret-of-at-least-32-characters'
python -m experiments.unified_distributed_ai.controller --host 0.0.0.0 --port 8765
\`\`\`

Worker with a local Ollama CPU model:
\`\`\`bash
export MF_SHARED_KEY='same-secret-as-controller'
CUDA_VISIBLE_DEVICES='' python -m experiments.unified_distributed_ai.worker \
  --id node-a --controller http://CONTROLLER:8765 \
  --advertise http://NODE_A_PRIVATE_IP:8766 --port 8766 \
  --inference-backend ollama --inference-endpoint http://NODE_A_PRIVATE_IP:11434 \
  --model qwen3.5:4b
\`\`\`
Start additional workers with unique IDs and their own reachable advertise and
inference-endpoint addresses. The controller receives model replica inventory
from each worker and routes requests to the least-loaded compatible replica.

Run local qualification:
\`\`\`bash
python -m experiments.unified_distributed_ai.smoke_test
\`\`\`

## API
- GET /health, GET /v1/workers
- POST /v1/register: authenticated worker registration
- POST /v1/dispatch: resource-aware single-task scheduling
- POST /v1/infer: route a chat request to an advertised Ollama/OpenAI-compatible replica
- POST /v1/pipeline: sequential activation pipeline
- POST /v1/moe: parallel reference expert dispatch
- POST /v1/models/plan: explicit distributed weight-shard ownership
- POST /v1/replicas: discover workers advertising a model replica

## Existing inference engines
Ollama and OpenAI-compatible adapters route requests to existing CPU model servers.
The llama.cpp RPC profile provides a launch configuration for dense model partitioning;
validate exact flags against the pinned build. Keep RPC private.

The built-in FP4 vector, integer matrix, pipeline and expert kernels are reference
workloads for testing placement and transport, not transformer kernels. The MoE
endpoint qualifies sparse dispatch mechanics; it does not yet extract experts from
arbitrary third-party checkpoints. The memory manifest plans shard ownership but
does not claim transparent shared RAM or automatic model-runtime checkpoint loading.

## CPU-only and security
Workers clear CUDA visibility and built-in kernels are CPU-only. Control-plane code
supports x86_64 and aarch64; performance equivalence is not assumed. Use a private
network or mutually authenticated TLS for untrusted networks. Do not expose worker
RPC ports publicly. Durable leases, encrypted transport, controller election and
checkpoint-aware expert extraction are hardening/integration work.

## Qualification boundary
A passing local two-worker test proves registration, authenticated dispatch, basic
FP4 arithmetic, pipeline, reference expert dispatch, replica routing, shard placement
and rejection of unsigned requests. It does not prove transformer speedup, model
accuracy or real-checkpoint MoE partitioning. Those require pinned real-model comparisons.
