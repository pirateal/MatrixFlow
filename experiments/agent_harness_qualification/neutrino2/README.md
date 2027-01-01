# Neutrino-2 + Fermion Collider qualification

This is an isolated MatrixFlow qualification experiment. It does not modify `main`.

## Target

- Model: Fermion Research Neutrino-2 (26.4B looped reasoning model, compressed server weights).
- Runtime: `fermion-research`, official local runtime.
- Harness: Fermion Collider, bundled with the runtime.
- API: local OpenAI-compatible `/v1/chat/completions`.
- CI backend: CPU on Ubuntu 24.04. This is a compatibility/correctness qualification, not a representative GPU performance benchmark.

## Qualification gates

1. Install and identify the runtime and Collider versions.
2. Inspect Collider's registered tools and confirm file, terminal, web-search and web-fetch tools are available.
3. Start the local Neutrino-2 API and verify its model endpoint.
4. Send a direct OpenAI-compatible function-calling request and require a structured `write_file` tool call.
5. Run an actual Collider agent task that creates files, executes Python, performs a live web search, fetches a result URL, and writes a sourced summary.
6. Independently verify output files and computed values; preserve logs and diagnostics as a GitHub Actions artifact.

## Important constraints

- Official Neutrino-2 weights are not an Ollama or llama.cpp model. This experiment uses Fermion's runtime.
- The GitHub-hosted runner uses CPU mode. The user's RTX 3060 12 GB workstation should be tested separately with the NVIDIA backend after the CPU path is qualified.
- A green runtime installation is not a pass. Only the independent verification artifact establishes actual tool execution.
- The web search and page fetch are Collider's built-in tools, distinct from terminal-only `curl` tests.
- Do not use this experiment to infer GPU throughput from CPU measurements.

## Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -U fermion-research
.venv/bin/fermion doctor
.venv/bin/fermion serve neutrino-2 --backend cpu --ctx 8k
# In another terminal:
.venv/bin/collider tools --all-tools --json
.venv/bin/collider --effort low --max-steps 14 --all-tools "Inspect this repo, run its tests, and report."
```

See the workflow artifact for versions, native tool-call response, Collider transcript, verifier output, resource use, and runtime logs.
