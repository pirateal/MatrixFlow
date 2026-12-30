# MatrixFlow Eight-Agent Swarm Experiment

## Scope

This experiment runs eight independent Ubuntu 24.04 GitHub-hosted workers in parallel. Each worker pulls the previously qualified local Ollama model `maternion/ling-3.0-tiny:8b`, runs OpenCode, and performs one bounded, read-only investigation of the MatrixFlow repository.

The experiment is isolated on branch `matrixflow-eight-agent-swarm-v1`. It does not modify or merge into `main`.

## Worker assignments

1. FP4 logic fabric
2. CPU cache and lattice execution
3. Internal networking and routing
4. Agent runtime and harnesses
5. GitHub runner orchestration
6. Distributed compute and scheduling
7. Test coverage and reproducibility
8. Independent architecture review

Each worker may write only its own report under `swarm-results/`. Source files, tests, workflows, and existing documentation are read-only to the agents.

## Execution and verification

- OS: Ubuntu 24.04 GitHub-hosted runner
- Model: `maternion/ling-3.0-tiny:8b`
- Inference: local Ollama, CPU-only
- Agent harness: OpenCode
- Parallelism: maximum eight workers
- Per-worker timeout: 35 minutes
- Per-worker evidence: runner information, OpenCode JSONL log, exit code, report, and model process snapshot where available
- Aggregation: checks that each of the eight report files exists and is at least 400 bytes

The aggregate report-delivery check does not establish that an agent's technical conclusions are correct. Human review and cross-checking against repository evidence remain required. A green workflow is not, by itself, proof of successful reasoning.

## Current execution

- Branch: `matrixflow-eight-agent-swarm-v1`
- Workflow: `.github/workflows/matrixflow-eight-agent-swarm.yml`
- Workflow run: [52768945665](https://github.com/pirateal/MatrixFlow/actions/runs/52768945665)
- Initial workflow commit: `49cc668789ac6dd3680f6c61641e0982f326e0d3`
- Model identifier correction commit: `477761dfba8f0321a8556b7f28d39c4eb4abd4ed`

At the time this document was created, the run had been accepted by GitHub Actions but worker job results were not yet available. Do not interpret this as eight workers having completed. Update this section with actual run status, worker results, artifacts, and observed failures after execution.

## Interpretation limits

This is a parallel multi-agent analysis and evidence-gathering experiment, not yet a persistent agent service or a live distributed MatrixFlow compute fabric. Workers are independent GitHub-hosted machines. This workflow does not provide shared memory, live peer-to-peer networking, durable task queues, automatic failover, or continuous service uptime. Session portability was separately demonstrated in the earlier OpenCode handover experiment; this workflow does not extend that proof.

## Safety and repository boundaries

- No changes to `main`.
- No agent source-code modifications.
- No Copilot.
- No credentials or cloud model API keys are required.
- Retain worker artifacts for 30 days; preserve final findings in this document after review.
