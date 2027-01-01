# Petals HyperCloud CPU qualification — 2027-01-01

Branch: `matrixflow-hypercloud-distributed-ai-v1`

## Current HyperCloud attempt

Workflow: [Run 53131248242](https://github.com/pirateal/MatrixFlow/actions/runs/53131248242)

- Model requested: `bigscience/bloom-560m`
- Four Ubuntu 24.04 CPU workers, assigned six transformer blocks each (0:6, 6:12, 12:18, 18:24).
- Petals runtime installed successfully on the workers and client: Petals 2.2.0.post1, Hivemind 1.1.10.post2, PyTorch 2.1.2 CPU.
- No model blocks were loaded and no tokens were generated in this attempt.
- All four workers failed while establishing the Hivemind/libp2p DHT transport. Worker logs report `P2PDaemonError: Daemon failed to start: failed to connect to bootstrap peers`.
- The client attempted the official Petals bootstrap peers (both DNS peers and their documented IPv4 addresses), plus the previously tested static relay set, but the P2P daemon did not start within its 60-second startup window.
- The run failed early; the 10-minute per-job timeout and bounded worker-process shutdown remain configured as safeguards.

The initial attempts also exposed and fixed a shell command continuation issue. The latest run uses a single-line worker launch command to avoid passing literal backslashes as arguments.

## Previously verified Petals inference

### BLOOM-560M, four workers

Workflow: [Run 52086577114](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114)

- Result: PASS
- Four independent CPU workers hosted all 24/24 transformer blocks.
- Generated 8 tokens in 7.17261381 seconds.
- End-to-end generation speed: 1.115 tokens/second.
- Model: `bigscience/bloom-560m`.
- Transport: Hivemind DHT + MatrixFlow static relay.
- The archived artifact reported 4 workers and all 24 remote blocks.

### BLOOM-1.1B BF16, two workers

Workflow: [Run 52083745047](https://github.com/pirateal/MatrixFlow/actions/runs/52083745047)

- Result: PASS
- Model: `bigscience/bloom-1b1`.
- Precision: BF16.
- Two CPU workers hosted all 24 transformer blocks, 12 blocks each.
- Generated 8 tokens in 6.086426946 seconds.
- End-to-end speed: 1.314400 tokens/second.
- Decode-only speed: 1.294916 tokens/second.
- Time to first token: 0.679789 seconds.
- Transport: Hivemind DHT + MatrixFlow static relay.

## Larger model validation (not inference)

Workflow: [Run 52729478120](https://github.com/pirateal/MatrixFlow/actions/runs/52729478120)

Model: `NousResearch/Hermes-3-Llama-3.1-8B`.

The validation job successfully:
- Loaded the model configuration and tokenizer.
- Retrieved the safetensors index.
- Confirmed 32 transformer layers and hidden size 4096.
- Identified four weight shards.
- Produced a four-worker layer partition plan (eight layers per worker).
- Estimated 32 GB of FP32 weights.

The actual generation job was skipped because the required high-cache Xeon worker acquisition did not complete. This is a configuration/sharding-plan validation only, not proof that the 8B weights were loaded or that inference succeeded.

## Model qualification matrix

| Model | Qualification |
|---|---|
| BLOOM-560M | Distributed inference verified, four workers |
| BLOOM-1.1B BF16 | Distributed inference verified, two workers |
| Hermes 3 Llama 3.1 8B | Configuration and four-way sharding plan verified; inference not yet verified |

## Next engineering step

The latest HyperCloud failure is a transport/bootstrap startup failure, not a Petals package installation failure or a model-generation performance result. Before repeating full model benchmarks, add a short network preflight for each documented Petals bootstrap endpoint and static relay, capture TCP reachability and DNS resolution, and make the MatrixFlow-controlled DHT/bootstrap path independent of a single public Petals bootstrap service. Keep all work on this isolated branch; do not merge to main.
