# Four-CPU runner smoke test

Date: 2026-12-26  
Branch: `cache-aware-matrixflow-lab`

## Verified result

**PASS — four separate GitHub-hosted runner jobs published identity records and one coordinator collected and validated all four.**

- Workflow run: [#51917026271](https://github.com/pirateal/MatrixFlow/actions/runs/51917026271)
- Workflow file: [matrixflow-four-cpu-smoke.yml](../../.github/workflows/matrixflow-four-cpu-smoke.yml)
- Workflow commit: `601a5d9ffb97fe9b1b3813352bc6040d4bae4031`
- Temporary mailbox issue: `498`
- Four worker jobs: all succeeded.
- Coordinator job: succeeded.
- Cleanup job: succeeded.
- Coordinator output: `DISTINCT_BOOT_IDS=4` and `FOUR_CPU_COMMUNICATION_SMOKE=PASS`.

The collected records showed four unique Linux boot IDs and these reported CPU models:

| Worker | CPU model |
|---:|---|
| 0 | AMD EPYC 9V45 96-Core Processor |
| 1 | Intel Xeon 6975P-C |
| 2 | AMD EPYC 7763 64-Core Processor |
| 3 | AMD EPYC 9V74 80-Core Processor |

This confirms the jobs ran in separate Linux environments, despite some runners reporting the same transient hostname.

## What this proves

1. Four independent GitHub Actions runner jobs can start concurrently.
2. Each worker can publish a uniquely identified status record to the shared GitHub issue mailbox.
3. A separate coordinator runner can retrieve the records and validate all four workers and their distinct Linux boot IDs.

**Transport scope:** this is an HTTPS/API-mediated rendezvous and aggregation test. It is not a direct worker-to-worker TCP, UDP, or libp2p mesh test. The earlier MatrixFlow cross-runner network experiments remain separate evidence.

## Test iterations and fixes

| Run | Outcome | Finding |
|---|---|---|
| [#51916455865](https://github.com/pirateal/MatrixFlow/actions/runs/51916455865) | Failed | Worker `curl` calls had malformed shell continuations and API authentication failed. |
| [#51916772798](https://github.com/pirateal/MatrixFlow/actions/runs/51916772798) | Failed after READY | Replacing `curl` with `gh api` fixed publishing. All four READY records were posted, but simultaneous per-worker polling exhausted the GitHub App installation API rate limit. |
| [#51917026271](https://github.com/pirateal/MatrixFlow/actions/runs/51917026271) | **Passed** | Workers publish once; one coordinator reads once and validates the four reports. |

The subsequent workflow cleanup was committed as `df538a60cc7d354d095a590b6f1c8c8e4979a4c7` to simplify CPU model extraction and ensure newline formatting. A verification run for that exact revision was queued at the time this note was written.

## Separate Hermes 3 8B benchmark

The four-worker Petals experiment is tracked independently:

- [Workflow run #51915303261](https://github.com/pirateal/MatrixFlow/actions/runs/51915303261)
- Model: `NousResearch/Hermes-3-Llama-3.1-8B`
- Intended layout: four CPU workers, eight transformer blocks each, 32 blocks total.
- Preflight: passed, including model architecture, tokenizer/chat template, sharded weight index, DHT adapter imports, and Python syntax tests.
- Last observed job state: all four worker server jobs and the distributed client job were still running.
- Token generation, full online block coverage, and tokens/second: **not yet verified** in that run.

### Final workflow revision verification\n\nThe hardened revision was also executed successfully:\n\n- [Workflow run #51917072740](https://github.com/pirateal/MatrixFlow/actions/runs/51917072740)\n- Four worker jobs: succeeded.\n- Coordinator validation: succeeded.\n- Coordinator output: four marker records, `DISTINCT_BOOT_IDS=4`, and `FOUR_CPU_COMMUNICATION_SMOKE=PASS`.\n- Final tested workflow commit: `df538a60cc7d354d095a590b6f1c8c8e4979a4c7`.\n- CPU models in this final run: Intel Xeon 6975P-C, AMD EPYC 7763, and two AMD EPYC 9V74 workers. The four boot IDs were distinct.\n\nDo not treat the 4-CPU smoke-test PASS as proof that the Hermes model has generated tokens. The latter requires the distributed inference log and metrics artifact.
