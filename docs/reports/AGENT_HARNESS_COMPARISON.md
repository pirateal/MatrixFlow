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



## Expanded model tournament — 2026-12-31

The initial three-model run is retained as the historical baseline. The follow-up workflow expands the model set to six while keeping the same three harnesses so model differences can be compared without changing the harness dimension.

### Expanded matrix

| Model | Role in comparison |
|---|---|
| `maternion/ling-3.0-tiny:8b` | Existing throughput and native tool-call leader |
| `lfm2.5:8b` | Existing qualified native tool-call baseline |
| `qwen3.5:4b` | Existing compact model baseline |
| `qwen2.5-coder:7b` | Dedicated code-specialist candidate |
| `deepseek-coder:6.7b` | Dedicated code-specialist candidate |
| `codegemma:7b` | Dedicated code-specialist candidate |

Harnesses remain OpenCode, Claude Code, and DeepSeek Harness. This produces 18 independent jobs, with at most three running concurrently. Each job pulls one model onto an Ubuntu 24.04 hosted runner and records CPU, memory, Ollama version, model metadata, generation speed, native tool-call behavior, session output, and independent task verification.

### Follow-up corrections

- Increased Ollama context from 8K to 16K to avoid repeating the known 11,552-token Claude Code prompt overflow. Actual context availability and memory use must still be recorded.
- DeepSeek Harness setup now uses a user-local npm prefix under `$HOME/.local`, avoiding the previous attempt to create a global `/usr/local/bin/dsh` symlink without permission.
- The independent verifier remains authoritative. A job is not a qualification pass unless the exact random-token/product JSON file is present and verified.
- Added a final job gate: missing task success or native structured tool-call success makes the job fail, even though logs and artifacts are still uploaded. A green workflow/job status can no longer hide a failed qualification.
- The previous run and its artifacts remain unchanged; this expanded run is a separate follow-up on this comparison branch.

### Next harness dimension

After this 18-job run identifies models that genuinely pass the task, add Aider and Pi as additional harnesses for those finalists. This avoids spending runner time on every model/harness combination before we know which models can reliably issue structured tool calls and complete the task. Aider's official Ollama guidance recommends the `ollama_chat/` model prefix; see https://github.com/Aider-AI/aider/blob/main/aider/website/docs/llms/ollama.md.

### Research references

- Ollama coding-model catalogue: https://ollama.com/search?q=coder
- Ollama lists Qwen2.5-Coder sizes including 7B, DeepSeek-Coder sizes including 6.7B, and other code-specialist candidates.
- Aider local Ollama setup: https://github.com/Aider-AI/aider/blob/main/aider/website/docs/llms/ollama.md
