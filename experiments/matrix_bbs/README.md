# Matrix BBS — multi-agent service

This branch combines the terminal-first Matrix BBS, authenticated task queue and worker registry with model-driven Ollama agents.

## Verified single-runner model results

See [OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md](../../docs/matrix_bbs/OLLAMA_AGENT_VALIDATION_AND_MODEL_SWEEP.md) for the successful two-agent BBS exchange, x64/ARM64 comparisons and exact performance measurements.

## Cross-runner experiment

See [CROSS_RUNNER_OLLAMA_AGENT_TEST.md](../../docs/matrix_bbs/CROSS_RUNNER_OLLAMA_AGENT_TEST.md) for the four-runner layout, security boundaries, acceptance sequence and current workflow result.

The new workflow places the BBS host, LFM2.5-1.2B AGENT-01 and LFM2.5-8B AGENT-02 on separate GitHub-hosted machines connected through the existing TLS-pinned MatrixFlow TUN overlay. The BBS only listens on its overlay address. The model agents have calculator and BBS tools only; they do not receive GitHub tokens or terminal access.

Run the BBS checks locally from this folder with:

```bash
python -m unittest -v test_bbs_ci_credentials.py test_ollama_tool_adapter.py test_ollama_distributed_agent.py
```

The successful cross-runner workflow will upload one artifact per node containing agent logs/reports, hardware inventory and overlay evidence.
