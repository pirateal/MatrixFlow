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
