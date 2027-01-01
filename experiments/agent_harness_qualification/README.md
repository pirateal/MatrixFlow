# MatrixFlow Ollama Agent Harness Qualification

## Purpose

Find a reliable open-source agent harness and a compatible local model. This experiment deliberately separates model capability from harness integration. A passing inference response is not an agent pass: the harness must actually create and read back a file.

## Initial candidate

- **Model:** `qwen3.5:4b` via Ollama.
- **Why:** Small enough for the 16-GB-class Ubuntu runner, available directly through Ollama, and documented for tool use / coding-agent integrations. This is a candidate to validate, not a pre-declared winner.
- **Runtime:** Ollama native API, not a hand-built llama.cpp OpenAI provider configuration.

## Harnesses under test

| Harness | Integration path | Test |
|---|---|---|
| Ollama API baseline | `/api/chat` with JSON function schema | Validate model emits a structured function call; execute the returned call in a constrained local test handler |
| Aider | `ollama_chat/<model>` | Edit a file in a disposable workspace |
| Goose | Native Ollama provider | Use developer tools to create and read a file |
| DeepSeek Harness (DSH) | `ollama launch dsh`, headless profile | Use agent tools to create and read a file |
| Cline CLI | `ollama launch cline`, JSON/headless mode | Use terminal/file tools to create and read a file |
| OpenCode | `ollama launch opencode` | Use Bash tool to create and read a file |

## Why these are included

- **Goose** has a native Ollama provider and a non-interactive `goose run` command.
- **DeepSeek Harness** is a dedicated coding agent with a headless one-shot profile and is explicitly supported by Ollama's launch integration.
- **Cline CLI** supports headless JSON operation and Ollama provider setup.
- **Aider** uses its Ollama chat integration and tests a different file-editing approach that does not depend on the same shell-tool execution pattern.
- **OpenCode** is retained as the baseline under test, but configured through Ollama's own supported launcher instead of the previous custom llama.cpp provider JSON.

## Correctness rules

1. Every job records runner CPU, memory, disk, Ollama version, model metadata and harness version.
2. The direct API baseline must return a valid `tool_calls` object with exact arguments. The harness result is measured separately.
3. Harness success requires the expected file to exist with exact contents. A model merely describing the action is a failure.
4. Installation, provider configuration, model/API, agent reasoning, tool execution and verification failures must remain distinguishable in logs.
5. Preserve all logs and artifacts, including failures.
6. A failed job is not silently converted into a successful qualification. The verification step returns non-zero on failure.
7. One model and identical task are used across harnesses for the first controlled comparison. Follow-up experiments can add more models once a stable harness is identified.

## Known constraints

- The direct API baseline validates function-call generation and our own constrained tool dispatcher; it does not by itself prove a harness integration.
- Aider is a file-editing harness rather than a general shell agent, so its task tests editing capability.
- DSH is a developer preview; version changes may affect CLI flags and configuration.
- Cline and OpenCode command-line setup can evolve; exact CLI output is retained.
- GitHub-hosted Ubuntu runners are CPU-only and have limited memory. This is a small-model compatibility test, not a large-model performance comparison.

## References

- Ollama tool calling: https://github.com/ollama/ollama/blob/main/docs/capabilities/tool-calling.mdx
- Ollama launch integrations: https://ollama.com/blog/launch
- Ollama Qwen3-Coder: https://ollama.com/library/qwen3-coder
- DeepSeek Harness integration: https://github.com/ollama/ollama/blob/main/docs/integrations/deepseek-harness.mdx
- DeepSeek Harness headless mode: https://github.com/deepseek-ai/deepseek-harness/tree/master/packages/bundle/headless
- Goose Ollama integration: https://github.com/ollama/ollama/blob/main/docs/integrations/goose.mdx
- Goose headless tasks: https://goose-docs.ai/docs/guides/running-tasks/
- Cline CLI: https://github.com/cline/cline/blob/main/docs/usage/cli-overview.mdx
- Aider Ollama: https://aider.chat/docs/llms/ollama.html

## Status

Initial workflow created. Awaiting GitHub Actions results before naming a preferred model or harness.
