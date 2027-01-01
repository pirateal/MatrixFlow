# MatrixFlow agent harness capability suite

This suite extends the initial harness smoke test. A harness only qualifies if it performs real side effects in a clean GitHub Actions workspace using Ollama `qwen3.5:4b`.

## Required capabilities

1. **File creation/editing:** create `agent_task.py`, `task-result.json`, `web-search-proof.json`, and `summary.md`.
2. **Terminal execution:** invoke `python3 agent_task.py` through the harness's terminal/shell capability.
3. **Python execution:** the script computes the sum of squares from 1 through 1000 (333833500) and writes the JSON result.
4. **Live web search:** use `curl` from the harness terminal to query the MediaWiki search API for Python programming language, and save the actual JSON response.
5. **Read-back and synthesis:** inspect the generated files and create a summary containing both the verified numeric result and the actual top search result title.

## Independent verification

The workflow runner, not the model, checks that all expected files exist, the numeric result is correct, the live search response is valid JSON with a result, and the summary includes both the expected sum and the actual search title. The harness process exit code is also retained. Logs and resource diagnostics are uploaded as artifacts even on failure.

The web-search subtest deliberately uses a public search API over HTTPS from the harness terminal. It proves network-backed search via shell, not a separately integrated browser/search extension. A later qualification can distinguish native browser/search tools from terminal-mediated web access.

## Harnesses

- Aider
- Goose
- DeepSeek Harness
- Cline CLI
- OpenCode

All use the same Ollama model and task. Aider is included as a coding-agent control even though its interaction model differs from tool-first agent frameworks.

## Interpretation

A harness passes only when independent verification passes. A successful install, model response, or plausible transcript is not a pass. Failure logs should be classified as install/configuration, model/tool selection, terminal execution, network access, or verification failure.

This experiment is isolated on `matrixflow-agent-harness-capability-suite-v1`. It does not modify `main`.
