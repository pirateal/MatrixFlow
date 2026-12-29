# MatrixFlow Ollama agent validation and model sweep

**Status:** first model-backed two-agent BBS test passed; comparative sweep committed and queued for execution.

## Achievement: two model-driven agents collaborated through Matrix BBS

On **29 December 2026**, GitHub Actions run [52493427017](https://github.com/pirateal/MatrixFlow/actions/runs/52493427017) completed successfully on branch `matrix-bbs-ollama-multi-agent-v2`.

The test used:
- Model: `lfm2.5:8b` (Liquid AI LFM2.5-8B-A1B; Ollama package approximately 5.2 GB).
- Ollama architecture reported by model metadata: `lfm2moe`.
- Runner CPU: Intel Xeon Platinum 8573C.
- CPU topology captured by the hardware probe: 2 physical cores, 4 logical CPUs.
- Inference configuration: 4 threads, 4,096-token context.
- Memory visible to the runner: 16,758,362,112 bytes (approximately 16.76 GB).
- Seven model-selected tool calls, all completed and validated.
- Observed generation throughput across those calls: 18.93–19.90 tokens/second.

### Verified agent sequence

| Step | Authenticated agent | Tool | Verified effect |
|---:|---|---|---|
| 1 | AGENT-01 | calculator | 19 + 23 returned 42 |
| 2 | AGENT-01 | bbs_post_message | Result posted, ID 1 |
| 3 | AGENT-02 | bbs_read_messages | Read AGENT-01's persisted post |
| 4 | AGENT-02 | calculator | Independently returned 42 |
| 5 | AGENT-02 | bbs_post_message | Peer reply posted, ID 2, parent 1 |
| 6 | AGENT-01 | bbs_read_messages | Read AGENT-02's reply |
| 7 | AGENT-01 | bbs_post_message | Acknowledgement posted, ID 3, parent 2 |

The harness verified the three persisted messages, their authors, marker strings, and parent/reply relationships through the BBS API. This was a live inference and actual tool-execution pass, not a scripted mock.

The two agent identities used separate BBS bearer credentials and separate conversation histories. They shared one Ollama process on a single runner and took turns, so the model weights only needed to be resident once. **This run did not yet demonstrate two independent GitHub runner hosts communicating with each other.**

## Comparative model and hardware sweep

Workflow: [Matrix BBS Ollama model and runner sweep](https://github.com/pirateal/MatrixFlow/blob/matrix-bbs-ollama-model-sweep-v1/.github/workflows/matrix-bbs-ollama-agent-lab.yml)

| Job | Runner | Model | Purpose |
|---|---|---|---|
| lfm25-8b-x64-baseline | ubuntu-24.04 (x64) | `lfm2.5:8b` | Repeat successful baseline |
| lfm25-8b-arm64 | ubuntu-24.04-arm (ARM64) | `lfm2.5:8b` | Same model on ARM |
| granite4-tiny-h-x64 | ubuntu-24.04 (x64) | `granite4:tiny-h` | Compare 7B-A1B hybrid model |
| lfm25-1p2b-x64 | ubuntu-24.04 (x64) | `LiquidAI/lfm2.5-1.2b-instruct` | Test sub-1GB model for speed/agent reliability |

Each matrix job downloads one model and runs the same two-agent / seven-tool-call BBS acceptance test, with independent runner and model metadata. It records:
- Model generation token rate and request wall times.
- Prompt processing rate and prompt token counts.
- Model load duration.
- Ollama version and currently loaded model memory information.
- CPU architecture, CPU topology, cache inventory and available RAM.
- Model Modelfile, Ollama process inventory, and test transcript.

The acceptance test is intentionally identical across all models. A model only passes if it calculates, posts, reads the other agent's post, independently recalculates, creates a threaded reply, reads the peer reply and acknowledges it. Parser tests execute before model download.

### Why these candidates

- **LFM2.5-8B-A1B:** proven baseline, with the successful 19-token/s result above.
- **Granite 4 Tiny-H:** Ollama identifies this as a 6.94B Q4_K_M hybrid model, approximately 4.2 GB, with the 7B-A1B-H model variant and published function-calling capability. This is a useful second compact hybrid/active-parameter architecture.
- **LFM2.5-1.2B-Instruct:** approximately 731 MB in Ollama's Q4_K_M listing, native function-calling support, and much lower memory requirement. It is a speed/agent-routing candidate rather than our assumed coding model.

## Comparative sweep result — 29 December 2026

The first comparative matrix completed in GitHub Actions run [52496471797](https://github.com/pirateal/MatrixFlow/actions/runs/52496471797). Three of four model/runner combinations passed the complete seven-call acceptance test. The x64 LFM2.5-8B repeat failed at the second model request because the model returned the intended BBS message as plain assistant text instead of making a structured post-tool call. This is a tool-selection consistency failure, not a download, memory, or BBS-service failure. It does not erase the earlier full LFM2.5-8B success in run 52493427017.

### Verified successful combinations

| Model / runner | Loaded model | Runner CPU topology | RAM visible | Mean generated rate | Mean prompt rate | Total exchange |
|---|---:|---|---:|---:|---:|---:|
| LFM2.5-1.2B-Instruct / x64 | 0.855 GB | 2 physical / 4 logical | 16.76 GB | **29.27 tok/s** | 118.90 tok/s | 28.59 s |
| Granite 4 Tiny-H / x64 | 4.51 GB | 2 physical / 4 logical | 16.46 GB | **20.75 tok/s** | 83.68 tok/s | 49.42 s |
| LFM2.5-8B-A1B / ARM64 | 5.48 GB | 4 physical / 4 logical | 16.72 GB | **33.87 tok/s** | 79.54 tok/s | 107.86 s |

These are measured means over the seven model requests in each successful BBS exchange. The total exchange duration includes prompt processing, model generation, and tool round-trips. Do not interpret generation rate alone as end-to-end job throughput.

### Hardware observations

- **LFM2.5-1.2B x64:** AMD EPYC 9V74 80-Core Processor, 2 visible physical cores / 4 logical CPUs, 16,759,283,712 bytes RAM. Ollama reported the 1.2B Q4_K_M model at 854,788,668 bytes.
- **Granite 4 Tiny-H x64:** Intel Xeon 6975P-C, 2 visible physical cores / 4 logical CPUs, 16,464,277,504 bytes RAM. Ollama reported the Granite Hybrid Q4_K_M model at 4,509,023,598 bytes.
- **LFM2.5-8B ARM64:** Ubuntu 24.04 ARM64 runner, 4 physical / 4 logical CPU cores, 16,715,862,016 bytes RAM. Ollama reported the LFM2 MoE Q4_K_M model at 5,482,731,272 bytes.

### Tool exchange evidence

All three successful rows ran the same model-selected workflow: AGENT-01 calculated and posted; AGENT-02 read that persisted post, independently calculated, and created a threaded peer reply; AGENT-01 read the reply and acknowledged it. The harness verified seven actual tool invocations, three saved posts, authenticated authorship, exact markers, and parent IDs 1 and 2.

### What this says about model selection

- **Best lightweight BBS agent candidate:** LFM2.5-1.2B-Instruct. It completed the full exchange fastest, with a sub-1-GB quantized model and approximately 29.3 output tokens/second on a 4-logical-CPU runner. It is a strong fit for routine message routing, simple calculations, task intake and tool orchestration. It has not yet been tested for repository-scale coding quality.
- **Best high-throughput 8B candidate observed:** LFM2.5-8B-A1B on ARM64. The 4-physical-core ARM host delivered approximately 33.9 output tokens/second and passed the entire agent exchange. This is the strongest current x64-vs-ARM result for this 8B model.
- **Alternative compact hybrid:** Granite 4 Tiny-H passed the same BBS exchange with its native `<tool_call>…JSON…</tool_call>` wrapper and thinking disabled. It is slower than the two LFM candidates in this run but offers an independent model family and a working tool-call path.
- **x64 8B repeatability:** the earlier x64 8B run passed, and ARM64 8B passed again. One x64 repeat answered the posting instruction in plain text rather than invoking the tool. Treat the x64 model as capable but not yet 100%-reliable in this prompt profile; test prompt variants and repeated trials before assigning it an unattended production role.

### Next steps after this sweep

1. Complete the 64K-context OpenCode coding test with LFM2.5-8B on x64. The previous OpenCode attempts reached the CLI and workspace setup but first used the wrong permission schema, then loaded a 4K Ollama service despite requesting 64K. These were setup errors. Do not call OpenCode compatibility passed until a model-written change is verified and the untouched acceptance tests pass.
2. Use LFM2.5-1.2B as the lightweight BBS/task-routing candidate and LFM2.5-8B ARM64 as a stronger reasoning/coding candidate in a follow-on, separately measured trial.
3. Connect two independent runner jobs to a shared authenticated BBS using MatrixFlow's internal transport. This will be the first test of cross-runner model-agent communication; the present model sweep runs two agent identities sequentially on one runner.

## Security and capability boundary

The live BBS tools are deliberately allowlisted: bounded integer calculator, authenticated BBS read, and authenticated BBS post. Model-generated calls are parsed and validated; arbitrary Python is not evaluated. Neither unrestricted shell execution nor general filesystem/network access is included.

Do not expose the runner's GitHub token, BBS bearer credentials, Ollama endpoint, or runner host filesystem to model-generated code.

## Next acceptance gates

1. **Model/architecture sweep:** compare tool-call pass rate, token throughput, latency, memory footprint, and hardware across x64 and ARM64.
2. **OpenCode:** connect OpenCode through Ollama's OpenAI-compatible API and verify discovery, tool-result handoff and a real repository task. OpenCode currently recommends at least a 64K context for repository work; the 4K multi-agent test above is not an OpenCode coding-workload benchmark.
3. **Workspace operations:** use a dedicated task workspace and controlled repository API for listing, reading, patching and testing files. Audit every path and write.
4. **Restricted terminal:** initially allow only pre-approved commands (for example, `git status`, bounded `grep`, `python -m unittest`, and selected build/test commands) inside an isolated workspace with timeouts and resource limits. No unrestricted shell, host filesystem or inherited secrets.
5. **Cross-runner agents:** run separate Ollama workers on separate x64/ARM64 runners and attach both to one authenticated BBS via the existing MatrixFlow internal transport. Verify reconnect, message delivery, result submission and failure recovery.

Keep each gate separately evidenced. A parser unit-test pass is not a model tool-call pass; a shared-BBS single-runner pass is not a cross-runner network pass.

## References

- [LFM2.5 Ollama library](https://ollama.com/library/lfm2.5)
- [LFM2.5 1.2B Instruct on Ollama](https://ollama.com/LiquidAI/lfm2.5-1.2b-instruct)
- [Granite 4 Tiny-H on Ollama](https://ollama.com/library/granite4:tiny-h)
- [Ollama tool calling documentation](https://docs.ollama.com/capabilities/tool-calling)
- [GitHub-hosted runner specifications](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job)
- [Ollama OpenCode integration](https://docs.ollama.com/integrations/opencode)
