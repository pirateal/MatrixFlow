# Project 2501 — Trainable Neural Cognitive Fusion

Date: 2026-12-29  
Branch: matrixflow-three-architecture-lab  
Workflow: .github/workflows/matrixflow-project-2501-neural-fusion.yml  
Implementation: experiments/ghostmesh/neural_cognitive_fusion.py

## Objective

Move the Project 2501 clone-versus-merger experiment beyond a fixed symbolic rule library. Each enrolled CPU worker now trains a compact neural policy, quantizes its learned weights into MatrixFlow-style signed FP4 nibbles, and contributes a distinct knowledge lens to a coordinator-managed fused policy.

The experiment remains deliberately small and synthetic. It does not download a language model or claim consciousness.

## Agent architecture

Each lens is a trainable 4-16-1 network:

- Four inputs are FP4 values in the range 0–15, normalized to 0–1.
- Sixteen hidden tanh units.
- One sigmoid output.
- Mini-batch back-propagation with deterministic seeds and a decaying learning rate.
- 2,048 training samples, 1,024 validation samples and 4,096 held-out samples per lens.

Each worker trains two agents:
1. An identical clone: the same role, initialization seed and training experience on all four workers.
2. A specialist: a unique role and independent training seed.

The four target functions are different nonlinear or relational properties of the four FP4 inputs:

| Lens | Learned relationship |
|---|---|
| 0 | Threshold on the sum of inputs a and b |
| 1 | Threshold on the product of inputs a and c |
| 2 | Whether input b is greater than input d |
| 3 | Whether the absolute difference between c and d crosses a threshold |

## MatrixFlow FP4 representation

After training, each row of weights and its bias are quantized independently to signed values from -7 to +7. Each parameter is stored as a 4-bit two's-complement nibble. A fixed-point row scale preserves the magnitude of that row.

Per lens:
- 97 trainable parameters.
- 388 parameter bits, or 49 packed bytes.
- 17 row scales, represented as 68 bytes in the reported storage accounting.

The fused object keeps a lens axis and separate layer, output-node and input-node-plus-bias dimensions. The model layout is recorded as:

`[lens=4][layer=2][output_node][input_node_plus_bias]`

The coordinator assembles specialist models without weight averaging. It combines their inferred outputs using nonlinear feedback:

- y2 = c2 XOR (c0 AND c1)
- y3 = c3 XOR (c1 AND c2)

This tests whether distinct trained components retain their identity while contributing to a shared computation.

## Distributed experiment

Four GitHub-hosted workers are enrolled: two x86-64 and two ARM64. Each produces an artifact receipt containing its platform inventory, model weights, quantization scales, data digests and model fingerprints.

The coordinator:
1. Validates all four worker identities and receipt digests.
2. Replays each of the eight training configurations (four clone receipts and four specialist receipts).
3. Checks that the clone FP4 model fingerprints match across architectures.
4. Assembles one clone baseline and one four-specialist fused policy.
5. Evaluates both on uniform and high-value-biased FP4 input distributions.
6. Modifies an actual packed FP4 parameter nibble, detects the changed fusion digest, and reconstructs the fusion from verified worker receipts.

The current message bus is GitHub Actions artifacts. The experiment does not yet use a live runner-to-runner network.

## Acceptance criteria

The workflow requires:
- Four valid worker receipts and eight coordinator training replays.
- Identical clone FP4 model fingerprints across x86-64 and ARM64.
- One active lens in the clone baseline and four in specialist fusion.
- Clone exact-output accuracy below 40%.
- Fused exact-output accuracy of at least 78% on both input distributions.
- Every fused lens at least 80% accurate on the standard held-out set.
- Successful FP4 nibble tamper detection and reconstruction.

These thresholds are practical pilot gates, not claims of general intelligence.

## Interpretation and limits

A successful result shows that several small neural policies can be trained independently on CPU runners, represented using packed FP4 parameters, assembled into a nonlinear multi-lens policy, and verified from distributed receipts. It does not establish that this method improves a full LLM, nor does it establish consciousness or human-like identity.

The next progression after this stage is to introduce a shared task environment in which agents learn different skills through reward feedback, and then compare simple parameter merging, role-preserving MatrixFlow tensor fusion, and transfer through a shared memory representation. The same trained specialist weights can also be tested against a tiny open-source language model or a small real workload after this synthetic control experiment is stable.
