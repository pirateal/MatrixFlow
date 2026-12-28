# Project 2501 Cognitive Fusion — Design Note

Date: 2026-12-29  
Branch: matrixflow-three-architecture-lab

## Purpose

Explore a Ghost in the Shell / Project 2501 idea as a measurable distributed-intelligence experiment: does a collective built by merging distinct experiences behave differently from a population of identical copies?

This first pilot is deliberately small and synthetic. It does not download a language model. Each CPU worker hosts a compact rule-learning agent that infers one nonlinear relationship among four FP4-valued inputs.

## Three architectural ideas

1. Cloning: four agents begin with the same deterministic state and same training experience. Their learned model and evidence digests must match.
2. Specialisation: four agents receive different experiences and learn four separate lenses.
3. Cognitive fusion: the coordinator preserves specialist identities and provenance in a four-lens structure. It does not average their parameters.

The final output combines the four learned components using nonlinear cross-lens feedback:

- y0 = c0
- y1 = c1
- y2 = c2 XOR (c0 AND c1)
- y3 = c3 XOR (c1 AND c2)

This is role-preserving tensor-style knowledge assembly: lens, feature-pair and candidate-rule axes remain explicit.

## Synthetic memory / ghost-hack test

After specialist memory is fused, the coordinator changes one stored rule identifier. It must detect that the fusion digest no longer matches, then rebuild the fused state from independently verified worker receipts. The test records whether detection and exact reconstruction succeed.

## Workload

Each agent searches a fixed library of 16 candidate rules over four feature pairs. It selects a candidate using training and validation examples. The four target rules are carry from addition, parity of a bitwise AND, the most-significant bit of an XOR, and bit-three of a product.

The verifier regenerates each worker's training and validation evidence from its deterministic seed, checks the receipt digest, confirms identical clone identities, and checks specialist coverage. Fused policies are evaluated on uniform held-out values and a second distribution biased toward higher FP4 values.

## Execution

Workflow: .github/workflows/matrixflow-project-2501-cognitive-fusion.yml

- Two x86-64 and two ARM64 GitHub-hosted runners.
- One small agent receipt per runner.
- Coordinator verification on a separate Linux runner.
- Artifacts are run-scoped; no live peer network is used in this stage.
- Jobs have bounded timeouts and need no external model downloads.

## Scope and limits

This tests whether distinct learned components, kept separate and recombined nonlinearly, solve the composite synthetic task better than identical copies. It also exercises provenance, distributed receipts, out-of-distribution evaluation, and recovery from a controlled memory edit.

It does not establish full LLM transfer, general intelligence, consciousness, or biological-style identity. The agents use a fixed hypothesis library rather than a neural language model. A later stage can replace the rule learner with a tiny trainable neural policy while retaining the clone / specialist / fusion experiment.

## Next extension

After the pilot passes, replace fixed symbolic rules with a compact trainable policy, preserve the 4D lens structure in MatrixFlow FP4 tensors, and move the same receipt protocol from Actions artifacts onto the authenticated MatrixFlow worker transport.

Implementation entry point: experiments/ghostmesh/cognitive_fusion.py
