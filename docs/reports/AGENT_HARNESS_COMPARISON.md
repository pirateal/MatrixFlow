# MatrixFlow CPU Agent Model / Harness Comparison

Branch: `matrixflow-agent-harness-comparison-v1`

## Objective

Select a CPU model + coding-agent harness for a persistent MatrixFlow agent service. Compare model speed, native structured tool calling, and verified agent execution rather than treating a successful chat response as a working coding agent.

## Test matrix

- Models: `lfm2.5:8b`, `qwen3.5:4b`, `maternion/ling-3.0-tiny:8b`
- Harnesses: OpenCode, Claude Code, DeepSeek Harness (DSH)
- Runtime: Ollama, CPU-only Ubuntu 24.04 GitHub-hosted runner, 4 vCPU / approximately 16 GiB RAM class
- Context: 8K, one model loaded at a time
- Qualification task: read a per-run random token and two integers, write an exact JSON result, execute a verifier, and pass independent verification.
- Direct benchmark: two warmed generation samples capped at 128 completion tokens; record generation tokens/s separately from prompt tokens/s; also test a native multiply function call.

## First LFM2.5-8B diagnostic batch

Run: https://github.com/pirateal/MatrixFlow/actions/runs/52762595365

| Harness | Direct generation speed | Native function call | End-to-end task | Diagnosis |
|---|---:|---|---|---|
| OpenCode | 36.96 t/s | Pass | Fail | Shell expanded the JSON key `$schema` under `set -u`, aborting before OpenCode started. |
| Claude Code | 35.64 t/s | Pass | Fail | CLI defaulted to a hosted Claude model and returned 404; it was not explicitly told to use the local Ollama model. |
| DeepSeek Harness | 16.69 t/s | Pass | Fail | Ollama's launcher stopped for confirmation because the install step omitted `--yes`; DSH never installed. |

The three speed readings are from different GitHub runner instances and should be treated as per-run observations, not a controlled harness speed comparison. The harness failures above are setup failures, not evidence that LFM2.5-8B itself cannot use the harnesses.

## Corrective changes

Commit `88c937eda3f00a797cbf382a730d7f70be611095` escaped `$schema` in the shell heredoc.

Commit `0d28ca0225566df020ad122e8088cc78f3193d23`:
- sets `cancel-in-progress: true` to replace stale queued comparison runs;
- explicitly passes `--model "$MODEL"` to Claude Code;
- uses `ollama launch dsh --model "$MODEL" --yes --config` so DSH can be installed non-interactively.

The corrected comparison run is pending/queued. Do not count any harness as qualified until the independent verifier passes.

## Persistent deployment considerations

All three harnesses can retain session state on disk, but GitHub-hosted runners are disposable. A persistent MatrixFlow service must hand over the harness session store and working state as part of the existing overlapping runner-cohort rotation; local disk alone is not persistence.

- DSH: headless mode is suitable for automation and stores durable sessions; it supports resuming by session ID.
- Claude Code: stores local JSONL session transcripts and supports `--continue` / `--resume`.
- OpenCode: supports saved sessions and ACP session load/resume; its session store and project workspace must be included in handover.

The deployment must follow MatrixFlow's GitHub-hosted runner constraint and 30-minute overlapping cohort rotation. Do not substitute a permanent VPS or assume a hosted runner's local disk survives rotation.

## Qualification rule

A model/harness pair qualifies only when:
1. the model loads within the 16 GiB CPU-only budget;
2. direct generation speed is recorded, with a target of at least 10 tokens/s;
3. native tool calling passes;
4. the harness actually invokes tools, creates the requested file, runs the verifier, and passes independent verification;
5. session state can be handed to a replacement runner and resumed.

