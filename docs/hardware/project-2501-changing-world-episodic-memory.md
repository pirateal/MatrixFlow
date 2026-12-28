# Project 2501 — Changing World, Episodic Memory and Skill Exchange

**Status:** first four-worker CPU experiment passed  
**Branch:** \`matrixflow-three-architecture-lab\`  
**GitHub Actions run:** [52328588864](https://github.com/pirateal/MatrixFlow/actions/runs/52328588864)  
**Report artifact:** [matrixflow-project-2501-changing-world-report](https://github.com/pirateal/MatrixFlow/actions/runs/52328588864/artifacts/18063297258)

## Purpose

Move Project 2501 beyond independent input/label samples into a sequential multi-agent environment. Agents should experience a world whose state changes as a consequence of their actions, retain episodic experience, exchange learned skills without erasing their identities, and be evaluated on delayed collective reward.

This is a compact neural-policy experiment, not a language model or a consciousness test.

## Implementation

Main source:

- \`experiments/ghostmesh/project_2501_changing_world.py\`
- \`.github/workflows/matrixflow-project-2501-changing-world.yml\`

The workflow uses four explicit GitHub-hosted CPU workers:

| Worker | CPU architecture | Assigned specialist |
|---|---|---|
| worker-x86-01 | x86_64 | sum-threshold |
| worker-x86-02 | x86_64 | cross-product |
| worker-arm-01 | aarch64 | value-order |
| worker-arm-02 | aarch64 | paired-gate |

Each worker trains a repeated role-0 clone and one specialist policy. All agents use the same compact 12-16-1 neural architecture and signed FP4 nibble weights with per-row fixed-point scales. Each specialist completes 192 episodes of eight sequential decisions (1,536 local decisions).

### Environment dynamics

Each observation contains:

- Four FP4-valued inputs, normalized to [0,1].
- Four role/context bits.
- Three environment-phase bits.
- The shared resource-pool value.

The world cycles through three rule phases: surge, crosswind and low-power. The phase changes every 16 decisions. Each agent selects a binary action and receives local reward (+1 or -1). Its action changes the resource state:

\`resource' = (resource + 1 + 2·action + (sum(inputs) mod 5)) mod 16\`

Later observations and rule thresholds therefore depend on previous actions. Each training episode also records a delayed local episode score after its eight decisions.

### Episodic memory and peer exchange

Every specialist retains 192 selected memory records: 64 from each of the three environment phases. Each record includes the observation, action, scalar reward, inferred target, episode/step coordinates, role and provenance identifier. Records are hashed and grouped by specialist identity.

The coordinator performs a ring exchange: every specialist receives the next specialist's memory capsule and fine-tunes a derived policy from it. The original specialist weights remain unchanged.

The coordinator also trains a separate generalist from the union of all four episodic banks. This is memory-based learning, not parameter averaging.

### Populations compared

1. **Identical clones:** repeat the same role-0 model across all four roles.
2. **Parameter average:** average the four specialist weight tensors, then requantize.
3. **Peer memory exchange:** preserve each recipient's original weights, then fine-tune a derived policy on a neighbour's episodic memory.
4. **Shared-memory generalist:** train one policy from the full set of four provenance-preserving memory banks.
5. **MatrixFlow identity fusion:** preserve the four original specialist policies as separate lenses and encode their four outputs with a reversible nonlinear cross-lens transform:

\`y_0=c_0; y_1=c_1; y_2=c_2 XOR (c_0 AND c_1); y_3=c_3 XOR (c_1 AND c_2)\`

The same output-code transform is used for every population so that the comparison is on a common four-bit output interface. The MatrixFlow population's distinctive property is its four preserved specialist policies, not a different scoring function.

### Evaluation

The coordinator evaluated five populations across three deterministic seeds (27001, 27002, 27003), using both the standard phase order and shifted phase order (2,0,1). Each evaluation seed contains 36 eight-step team episodes. At each world tick, all four agents act on the same state and their actions alter the shared resource pool.

The delayed team reward is calculated only after each eight-step team episode:

\`team_reward = 2 × (exact_joint_steps / 8) − 1\`

A joint step is exact only when all four specialist outputs match their corresponding targets. The phase-shifted evaluation reorders the three known environment phases; it is a distribution/order robustness check, not a previously unseen task.

## Results

### Standard phase order

Mean across three evaluation seeds:

| Population | Bit accuracy | Exact joint step | Mean delayed team reward | Positive-reward episodes |
|---|---:|---:|---:|---:|
| Identical clones | 44.01% | 3.01% | -0.940 | 0.00% |
| Parameter average | 63.19% | 15.74% | -0.685 | 0.93% |
| Peer memory exchange | **71.15%** | 25.00% | -0.500 | 1.85% |
| Shared-memory generalist | 68.92% | **27.89%** | **-0.442** | 7.41% |
| MatrixFlow identity fusion | 70.86% | 27.43% | -0.451 | 7.41% |

### Phase-order-shifted evaluation

| Population | Bit accuracy | Exact joint step | Mean delayed team reward |
|---|---:|---:|---:|
| Identical clones | 45.08% | 3.12% | -0.938 |
| Parameter average | 63.89% | 16.55% | -0.669 |
| Peer memory exchange | 70.57% | 24.31% | -0.514 |
| Shared-memory generalist | 68.52% | 27.66% | -0.447 |
| MatrixFlow identity fusion | **71.30%** | 27.66% | -0.447 |

### Worker training summary

| Worker | Specialist training accuracy | Memory records | Training time |
|---|---:|---:|---:|
| worker-x86-01 | 63.09% | 192 | 231.0 ms |
| worker-x86-02 | 73.50% | 192 | 297.1 ms |
| worker-arm-01 | 52.67% | 192 | 422.5 ms |
| worker-arm-02 | 72.40% | 192 | 422.8 ms |

The worker times are single-run telemetry, not a controlled CPU performance benchmark.

## Interpretation

The experiment validates the main mechanics:

- Four heterogeneous CPU workers trained independently.
- Identical clone FP4 model fingerprints matched across x86_64 and aarch64.
- The world changed as a direct consequence of agent actions.
- Memory was retained across three changing phases.
- Four skill capsules were exchanged while original specialist policies remained intact.
- A shared-memory generalist was trained from the combined experience.
- The coordinator replayed all eight worker training configurations.
- Four distinct memory roots and four distinct specialist identity roots were verified.
- A deliberately corrupted memory value was detected and reconstructed from worker receipts.

The results do **not** establish that nonlinear MatrixFlow fusion is already superior. Peer memory exchange had the highest bit accuracy in the standard order. The shared-memory generalist had the highest exact joint-step rate (27.89%), only 0.46 percentage points ahead of identity fusion (27.43%). In the phase-order-shifted test, both shared-memory generalist and identity fusion reached 27.66% exact joint steps. These small differences are not enough to claim a statistically robust winner.

The negative mean team rewards show how difficult the all-four-agents-correct objective remains. Better per-agent accuracy does not automatically produce reliable collective behaviour.

One implementation limitation is especially important: delayed local and team episode rewards are currently recorded and scored, but the delayed team reward is **not yet fed back into gradient updates**. Local scalar feedback drives the supervised-from-reward replay updates. The collective reward is an evaluation signal at this stage, not yet a cooperative credit-assignment mechanism.

Worker-to-coordinator transport still uses run-scoped GitHub Actions artifacts. This experiment does not exercise live inter-worker networking or RDMA.

## Recommended next experiment

Add a genuine delayed-credit stage:

1. Record each agent's action sequence, local reward, shared resource transitions and final team reward.
2. Feed delayed team reward back into learning using a small reward-weighted replay or policy-gradient update.
3. Compare local-only learning, shared team reward, peer-memory exchange and MatrixFlow fusion.
4. Introduce controlled skill removal and recovery: temporarily withdraw one specialist's memory, then test whether the collective can reconstruct the missing capability from other agents' records.
5. Repeat across several new seeds and phase schedules before drawing conclusions.

Keep the same four-worker x86_64/ARM64 setup and compact run size. Only expand the workload if the delayed-credit experiment produces stable improvements.
