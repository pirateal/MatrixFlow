# Project 2501 — Shared Reward Environment

Date: 2026-12-29  
Branch: matrixflow-three-architecture-lab  
Workflow: .github/workflows/matrixflow-project-2501-shared-environment.yml  
Implementation: experiments/ghostmesh/shared_reward_environment.py

## Purpose

Extend Project 2501 from fixed supervised skill learning to a shared artificial environment in which independently embodied CPU agents act, receive reward feedback, and learn different capabilities. Compare three collective architectures: identical clones, conventional parameter averaging, and MatrixFlow role-preserving nonlinear fusion.

This is a compact synthetic cooperative environment, not a language model or a consciousness test.

## Environment model

Each episode presents four FP4-valued inputs (0–15) and a four-bit one-hot task context. An agent selects a binary action. The environment returns only scalar reward:

- +1 for a correct action.
- -1 for an incorrect action.

The learner receives its own action and reward, infers which action would have received positive reward, and updates its policy through back-propagation. Training examples are collected through episodes; target labels are not passed directly into the learner's optimizer.

The four distinct environment tasks are:

| Specialist | Task |
|---|---|
| sum-threshold | Whether normalized inputs a + b reach 1.0 |
| cross-product | Whether normalized a × c reaches 0.36 |
| value-order | Whether b is greater than d |
| distance-band | Whether absolute difference between c and d reaches 0.45 |

The four outputs form one cooperative team result. Two output bits contain nonlinear cross-specialist interactions:

- y2 = c2 XOR (c0 AND c1)
- y3 = c3 XOR (c1 AND c2)

Agents are therefore trained on separate skills, while the collective is scored on the combined task.

## Neural policy

Each agent trains an 8-16-1 network:
- Four normalized FP4 state inputs.
- Four task-context inputs.
- Sixteen tanh hidden units.
- One sigmoid output.
- Deterministic initialization and 60 reward-feedback training epochs.
- 1,024 episodes per epoch.

All specialist networks begin from a common initialization so parameter averaging is a meaningful aligned baseline. Their experience streams and task roles differ.

## Three collective architectures

### A. Identical clones

All workers train the same role-0 network from the same initialization and experience seed. The coordinator checks that their quantized fingerprints match across x86-64 and ARM64.

### B. Conventional parameter averaging

The coordinator dequantizes each of the four specialist networks, averages corresponding parameters, and requantizes one universal policy. The task context is included in the input, so this baseline can in principle learn to distinguish the four tasks. It is not intentionally deprived of task identity.

### C. MatrixFlow fusion

The coordinator preserves four independently trained specialist policies in distinct lens slots. Each lens keeps its identity and experience provenance. Their outputs are coupled through nonlinear cross-lens feedback rather than averaged.

The fused layout is recorded as:

`[lens=4][layer=2][output=1][input=8+bias]`

## FP4 encoding

Each neural row is quantized independently to signed 4-bit two's-complement values in the range -7 to +7, paired into bytes, with a per-row fixed-point scale.

For the 8-16-1 network:
- 161 trainable parameters.
- 89 packed parameter bytes after per-row nibble padding.
- 17 row scales, currently accounted for as 68 bytes of scale metadata.

The report includes both parameter count and actual byte payload, avoiding the assumption that row-wise nibble packing has no padding cost.

## Distributed execution and verification

Four enrolled GitHub-hosted runners train the agents: two x86-64 and two ARM64. Each worker uploads:
- Its clone and specialist policies.
- The quantized FP4 parameters and scales.
- The deterministic reward-episode digests.
- Training reward rate, validation accuracy and held-out accuracy.
- Hardware and software inventory.

The coordinator:
1. Validates each worker identity and receipt digest.
2. Replays the eight worker training configurations.
3. Verifies clone fingerprints match across architectures.
4. Builds the averaged model and role-preserving fusion.
5. Evaluates all approaches on uniform and high-value-biased held-out episodes.
6. Alters an actual FP4 parameter nibble, detects the changed fusion digest, and reconstructs the fused memory from verified worker receipts.

Worker messages are currently passed as run-scoped GitHub Actions artifacts. Live worker networking remains a separate follow-up.

## Interpretation and limits

The experiment measures whether specialist reward-trained policies, kept distinct and recombined nonlinearly, produce a stronger composite result than identical copies or a single conventional averaged policy. It also measures the reward response, individual specialist performance, distribution shift, FP4 representation and memory recovery.

The reward is simple deterministic feedback, so this is not a broad reinforcement-learning benchmark. It does not prove general intelligence, LLM performance, sentience or consciousness. Worker timings are telemetry, not controlled architecture benchmarks.

## Next progression

If MatrixFlow fusion outperforms the averaged baseline, expand the environment to sequential episodes with state transitions and delayed team rewards. Let agents acquire skills through longer interactions, retain episodic memory, and measure whether skills transfer after fusion. The next comparison should include policy distillation and learned gating in addition to parameter averaging and role-preserving MatrixFlow fusion.


## First successful runner result

Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52327378233  
All five jobs passed: four reward-learning workers and the coordinator.

| Collective architecture | Exact composite accuracy |
|---|---:|
| Identical clone baseline | 11.67% |
| Conventional parameter average | 18.12% |
| MatrixFlow specialist fusion | 88.16% |
| MatrixFlow fusion, shifted input distribution | 82.79% |

Individual specialist held-out FP4 accuracies from the worker receipts:

| Worker | CPU architecture | Specialist | Accuracy |
|---|---|---|---:|
| worker-x86-01 | x86-64 | sum-threshold | 100.00% |
| worker-x86-02 | x86-64 | cross-product | 97.05% |
| worker-arm-01 | ARM64 | value-order | 99.85% |
| worker-arm-02 | ARM64 | high-pair-and | 91.72% |

The coordinator verified four worker receipts and replayed all eight clone/specialist training configurations. Identical clone FP4 fingerprints matched across x86-64 and ARM64. It also changed a packed FP4 nibble, detected the digest mismatch, and reconstructed the fusion from verified worker receipts.

The result supports this particular role-preserving design on the synthetic environment. It does not establish that parameter averaging is generally inferior: this is one small architecture, one task family, one optimizer and one seed family. Follow-up trials should vary seeds and tasks before drawing broader conclusions.
