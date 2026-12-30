# MatrixFlow CPU Agent Model and Harness Qualification

**Status:** Initial qualification recorded; Ling-3.0-tiny + OpenCode is the first proven candidate.  
**Branch:** `matrixflow-agent-harness-qualification-v1`  
**Scope:** CPU-only GitHub-hosted Linux runner, local Ollama model serving, tool-use harnesses, session continuity and runner replacement.  
**Main branch:** Not changed. No merge performed.

## Executive result

The strongest qualified combination from this test series is:

> **`maternion/ling-3.0-tiny:8b` + Ollama + OpenCode**

It measured **31.87 generated tokens/s** on the test runner, passed a native function-call check, completed a real read/write/shell task through OpenCode, passed an independent verifier, resumed the same OpenCode session in a new CLI process, and then resumed that same session on a separate replacement GitHub runner after restoring the saved OpenCode state.

The cross-runner test is important: it demonstrates that an agent session can be moved with its conversation/session state and continued by another worker, rather than being tied to the original process or machine.

This is a successful **session portability and recovery proof**, not yet a production persistent-service qualification. Continuous daemon uptime, long-term durable storage, encrypted state replication, concurrent agents and automatic failover orchestration remain separate work.

## Test environment

The model qualification workflow ran each model in its own job to avoid simultaneous model memory pressure.

- OS: Ubuntu 24.04 / x86-64 Linux.
- CPU allocation: 4 vCPU.
- Guest-visible memory: approximately 16 GiB.
- Execution: CPU-only Ollama; no GPU offload configured.
- Ollama: one loaded model at a time, 16K context, one parallel request, 30-minute keep-alive.
- Hardware is virtualized and is not a dedicated bare-metal CPU benchmark. Reported tokens/s are runner-specific and should not be treated as universal model throughput.

Observed CPU identities:
- Ling and Qwen jobs: AMD EPYC 9V45 virtual CPU, 4 vCPU, 32 MiB reported L3.
- LFM job: AMD EPYC 7763 virtual CPU, 4 vCPU, 32 MiB reported L3.

## Direct model results

Generation throughput is the median of two 128-token generation samples from Ollama's `eval_count / eval_duration`. Prompt processing speed is a separate metric and is not included in the generation ranking.

| Model | Median generation | Native function call | OpenCode task | Same-run session resume | Overall |
|---|---:|---|---|---|---|
| `maternion/ling-3.0-tiny:8b` | **31.87 tok/s** | Pass | **Pass** | **Pass** | **Qualified** |
| `lfm2.5:8b` | **22.17 tok/s** | Pass | Timed out at 300 s | Not reached | Not qualified yet |
| `qwen3.5:4b` | **6.27 tok/s** | Fail | Timed out at 300 s | Not reached | Not qualified |

### Ling-3.0-tiny:8b

- Median generation: 31.868 tok/s (samples: 32.0-class; exact sample values are in the run artifact).
- Native Ollama function call: passed; model emitted the required `multiply(a=17,b=19)` call with the expected arguments.
- OpenCode task: passed in 64.056 seconds.
- Agent used OpenCode's read tool to inspect a random-token input file, write an answer file, and run a Python verifier through the shell tool.
- Independent verification: `MATRIXFLOW_HARNESS_TASK_PASS`; expected product was 323 and the copied random token matched.
- Same-runner session resume: passed after the original CLI process exited and the task files were removed. The model returned the exact random token from prior session context.
- Separate-runner session restore: passed; see the cross-runner proof below.

### LFM2.5:8b

- Median generation: 22.172 tok/s.
- Native Ollama function call: passed with the expected function name and arguments.
- OpenCode: timed out after 300 seconds; no verified output file was created.
- Claude Code: CLI exited zero, but the independent verifier found no output file. This is not a task pass.
- DeepSeek Harness: stopped before model execution because its configured route selected `deepseek-official` and no `DEEPSEEK_API_KEY` was present.
- Conclusion: promising speed and native tool-call behavior, but not yet a usable qualified harness combination.

### Qwen3.5:4b

- Median generation: 6.268 tok/s.
- Native function call: failed the required structured-call check.
- OpenCode: timed out after 300 seconds without a verified output file.
- Claude Code: provider rejected the request because the assembled prompt was 30,932 tokens while the configured context was 16,384.
- DeepSeek Harness: stopped before model execution because its configured route selected `deepseek-official` and no `DEEPSEEK_API_KEY` was present.
- Conclusion: below the target speed in this runner configuration and not qualified for the current harness.

## Cross-runner OpenCode session handover

**Result: PASS**

The cross-runner workflow used a separate Ubuntu 24.04 GitHub runner. It:

1. Installed Ollama and pulled the same Ling model again.
2. Installed OpenCode.
3. Downloaded the session-state artifact from the model-test run.
4. Restored the OpenCode user state/database and session metadata into the replacement runner's home directory.
5. Loaded the original session ID and resumed the conversation using the restored state.
6. Asked the model to return the random token from the original task without reading any files or using tools.
7. Compared the returned token to the original expected value.

The replacement runner returned the exact token. The process exit code was zero and the workflow wrote `CROSS_RUNNER_SESSION_RESUME_PASS`.

This establishes that the OpenCode session can survive:
- termination of the original CLI process;
- deletion of the task's input and answer files;
- replacement of the original runner with a different runner;
- restoration from a saved state artifact.

It does **not** yet establish automatic MatrixFlow controller failover, live session replication, encrypted transport/storage, or a continuously running persistent worker service. Those should be the next integration tests.

## Harness findings and required fixes

### OpenCode

- **Ling:** fully qualified, including same-process-boundary resume and separate-runner restore.
- **LFM:** timed out at the 300-second harness limit. It did not produce a verifier-approved answer.
- **Qwen:** timed out at the 300-second harness limit. It did not produce a verifier-approved answer.

OpenCode is the only harness with a fully verified model result in this series.

### Claude Code

The first adapter test assigned a 16K context. Claude Code's assembled system prompt exceeded that limit:
- Ling request: 30,932 tokens versus 16,384 available.
- Qwen request: provider returned a context-length error.

LFM ran for 222 seconds and exited zero, but did not create the expected answer file, so the task failed verification.

Next attempt: configure a context large enough for Claude Code's actual prompt (start at 32K if the model/runtime can support it), reduce unnecessary built-in prompt/tool overhead where possible, and repeat the independent file-verification task. Do not count a zero CLI exit code as a pass.

### DeepSeek Harness (DSH)

The CLI installation itself succeeded, but its provider route was not actually configured to use the local Ollama model. It selected `deepseek-official` and failed with `MISSING_CREDENTIAL` because no DeepSeek API key was provided.

This is a harness configuration failure, not evidence that the local model cannot use tools. Next attempt: correct the DSH provider/model patch so that its inference route targets the local Ollama OpenAI-compatible endpoint; do not add a cloud API key just to mask the routing error. Then rerun the same task and session-resume test.

## Qualification criteria used

A model is not selected for persistent operation based on tokens/s alone. A qualified combination must:

1. Meet the target generation speed (initial target: greater than 10 tokens/s).
2. Pass a native structured function-call check.
3. Complete a real harness task using tools (read, write and shell).
4. Pass an independent verifier, not merely return a plausible natural-language answer.
5. Resume its conversation after the original CLI process exits.
6. Resume from restored state on a different runner for cross-runner qualification.
7. Stay within the available memory budget with the chosen context length.

## Current recommendation

Use **Ling-3.0-tiny:8b + Ollama + OpenCode** as the reference MatrixFlow persistent-agent prototype. Preserve its session export/restore method as the first working recovery path.

Keep LFM2.5:8b as the next model to qualify: its 22.17 tok/s and native tool call are encouraging, but the OpenCode task did not complete. Do not promote Qwen3.5:4b under this 4-vCPU test configuration.

Do not label Claude Code or DSH as model failures yet. Their current results expose adapter/context and provider-routing problems that need to be fixed before a fair harness comparison.

## Reproduction and evidence

- Model qualification workflow run: [52765584326](https://github.com/pirateal/MatrixFlow/actions/runs/52765584326)
- Cross-runner handover workflow run: [52766819183](https://github.com/pirateal/MatrixFlow/actions/runs/52766819183)
- Qualification branch: `matrixflow-agent-harness-qualification-v1`
- Handover branch: `matrixflow-agent-opencode-handover-v1`
- The run uploaded per-model JSON summaries, raw harness session logs, hardware inventories, memory snapshots and OpenCode state archives as GitHub Actions artifacts. At the time this report was written, those artifacts were scheduled to expire on 2027-01-29; this report preserves the key conclusions beyond that artifact-retention window.

Key artifact IDs:
- Ling: `18246438820`
- Qwen: `18246843720`
- LFM: `18248430320`
- Cross-runner handover: `18246913746`

## Follow-up work

1. Build a small MatrixFlow session-state export/import utility around the proven OpenCode state files; keep it versioned and integrity-checked.
2. Add authenticated, encrypted transfer and checksum verification to the existing MatrixFlow worker network.
3. Integrate session restore into controller failover and test worker loss/replacement automatically.
4. Fix DSH's local provider route and Claude Code's context configuration.
5. Rerun LFM with a reduced OpenCode agent prompt and a longer task timeout; then qualify more models using the same harness task.
6. Add long-duration tests for a persistent worker, queue recovery, reconnects, and multiple simultaneous agents.

---
This report records measured evidence and explicitly separates model throughput, harness compatibility, session persistence, and production-service readiness.
