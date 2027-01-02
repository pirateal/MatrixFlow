# MatrixFlow Unified Distributed AI Fabric

A CPU-first distributed AI fabric with replicated inference, dense-model partitioning
through existing engines, sequential pipeline execution, sparse expert dispatch,
explicit model-weight placement and verified content-addressed shard transfer.
MatrixFlow owns discovery, scheduling, routing and resource placement; established
inference engines retain model semantics.

## Start with mutual TLS

Use a private CA to issue a server/client certificate for the controller and each
worker. Certificates need appropriate DNS/IP subject alternative names and clientAuth
plus serverAuth extended key usages. Set the same high-entropy HMAC key on every node.

Controller:
\`\`\`bash
export MF_SHARED_KEY='replace-with-a-random-secret-of-at-least-32-characters'
export MF_TLS_CA=/etc/matrixflow/ca.crt
export MF_TLS_CERT=/etc/matrixflow/controller.crt
export MF_TLS_KEY=/etc/matrixflow/controller.key
python -m experiments.unified_distributed_ai.controller --host 0.0.0.0 --port 8765 \
  --tls-cert /etc/matrixflow/controller.crt --tls-key /etc/matrixflow/controller.key \
  --client-ca /etc/matrixflow/ca.crt
\`\`\`

Worker with a local Ollama CPU model:
\`\`\`bash
export MF_SHARED_KEY='same-secret-as-controller'
export MF_TLS_CA=/etc/matrixflow/ca.crt
export MF_TLS_CERT=/etc/matrixflow/node-a.crt
export MF_TLS_KEY=/etc/matrixflow/node-a.key
CUDA_VISIBLE_DEVICES='' python -m experiments.unified_distributed_ai.worker \
  --id node-a --controller https://CONTROLLER:8765 \
  --advertise https://NODE_A_PRIVATE_IP:8766 --port 8766 \
  --tls-cert /etc/matrixflow/node-a.crt --tls-key /etc/matrixflow/node-a.key \
  --client-ca /etc/matrixflow/ca.crt \
  --inference-backend ollama --inference-endpoint http://NODE_A_PRIVATE_IP:11434 \
  --model qwen3.5:4b --storage-dir /var/lib/matrixflow/worker
\`\`\`
The controller persists its worker registry in SQLite WAL mode; choose a durable state-db path. Workers refresh their registrations periodically, so they reappear after a controller restart. Start additional workers with unique IDs, certificates and reachable endpoints. Each
worker advertises the model replicas it already hosts. The controller routes requests
to the least-loaded compatible replica. Outbound HTTPS calls use MF_TLS_CA,
MF_TLS_CERT and MF_TLS_KEY. HMAC authenticates requests and prevents replay; TLS
provides transport confidentiality and peer authentication.

## API
- GET /health, GET /v1/workers
- POST /v1/register: authenticated worker registration
- POST /v1/dispatch: resource-aware single-task scheduling
- POST /v1/infer: route chat requests to advertised Ollama/OpenAI-compatible replicas
- POST /v1/pipeline: sequential activation pipeline
- POST /v1/moe: score-based top-k expert selection and parallel reference dispatch
- POST /v1/models/plan: explicit distributed weight-shard ownership
- POST /v1/store/chunk and GET /v1/store/chunk/SHA256: authenticated chunk transfer and retrieval
- POST /v1/replicas: discover workers advertising a model replica

## Model memory and transfer
Build a manifest without reading a complete model into RAM:
\`\`\`python
import os
from experiments.unified_distributed_ai.memory_fabric import build_manifest, transfer_plan
from experiments.unified_distributed_ai.scheduler import plan_model
from experiments.unified_distributed_ai.protocol import request_json

manifest = build_manifest("my-model", ["/models/part-1.gguf", "/models/part-2.gguf"])
workers = request_json("https://CONTROLLER:8765/v1/workers")["workers"]
plan = plan_model(manifest, workers)
files = {"part-1.gguf": "/models/part-1.gguf", "part-2.gguf": "/models/part-2.gguf"}
shared_key = os.environ["MF_SHARED_KEY"]
transfer_plan(manifest, plan, {w["worker_id"]: w for w in workers}, files, shared_key)
\`\`\`
Each shard is SHA-256 verified before transfer and again on retrieval. The worker stores
chunks by content hash and atomically writes them to disk. Re-running a transfer verifies
and skips chunks already present, so interrupted transfers can resume idempotently. This moves model bytes to
assigned workers; the plan does not yet inject arbitrary shards into a model runtime.

## Existing inference engines and native kernels
Ollama and OpenAI-compatible adapters route requests to existing CPU model servers.
The llama.cpp RPC profile emits the ggml-rpc-server worker command and llama-cli client
command used by the existing four-worker CPU overlay experiment. The repository also
contains .github/workflows/matrixflow-hypercloud-distributed-gemma3.yml and
experiments/distributed_llm/run_comparison.py for that dense-model backend. Run that
workflow manually when qualifying model capacity across several runners. Keep RPC
inside the authenticated private overlay; do not expose its worker ports publicly.

The built-in FP4 kernel implements MatrixFlow's 4-bit node domain (unsigned values
0..15), packed two nibbles per byte, modulo-16 addition and widened integer matrix
accumulation. It is not IEEE FP4 floating-point quantization. The worker reports CPU
load, cache hierarchy and registration RTT estimates; the scheduler can prefer a worker
whose cache can hold a requested working set. The MoE router accepts gate scores and
dispatches the selected top-k expert set. These are reference kernels and routing
mechanics, not transformer kernels or arbitrary checkpoint expert extraction.

## CPU-only and security
Workers clear CUDA visibility and built-in kernels are CPU-only. Control-plane code
supports x86_64 and aarch64; performance equivalence is not assumed. HMAC provides
request authentication/integrity; mutually authenticated TLS provides confidentiality
and peer authentication. Do not expose worker RPC ports publicly. Durable leases,
controller election and checkpoint-aware expert extraction remain hardening/integration
work.

## Qualification
Run the local test with the optional MF_TEST_TLS=1 environment and TLS identity
variables set, or run the GitHub Actions workflow. CI covers authenticated dispatch,
mutual TLS in both directions, packed FP4, FP4 matrix arithmetic, cross-worker pipeline,
top-k expert placement, cache-aware scheduling, replica routing, distributed weight
placement, content-addressed shard transfer and remote SHA-256 verification. A separate
CPU Ollama job loads Qwen2.5 0.5B on two independent model servers and checks that
simultaneous requests are routed to both replicas.

Passing these tests proves the listed fabric mechanics. It does not prove distributed
transformer layer execution, lower token latency, or arbitrary checkpoint MoE
partitioning. Those require pinned model-specific adapter experiments and matched
single-node baselines.
