# HyperCloud Autonomous Intelligence (HAI)

A CPU-only, distributed, research-first autonomous AI system.

## Mission

Build an autonomous research and engineering intelligence that discovers AI research and models, forms testable hypotheses, runs reproducible experiments, evaluates evidence, accumulates durable knowledge, and proposes measured improvements to its own software and workflows.

## Operating profile

- Autonomy: maximum for bounded research, analysis, coding in isolated workspaces, tests, and benchmark execution.
- Research priority: AI architectures, model capabilities, training/inference methods, agent systems, evaluation, and computational substrates.
- Hardware: CPU-only; Linux x86-64 and ARM64 are first-class targets.
- Distribution: controller + independently scheduled workers; prefer independent experiments before attempting tightly coupled model parallelism.
- Storage: persistent artifact/model cache, SQLite research ledger, content hashes, reproducible experiment records.
- MatrixFlow: optional execution/networking substrate behind explicit adapters; HAI remains independently runnable.

## First implementation

- Portable CPU/RAM/storage inventory.
- Durable SQLite research ledger.
- Hugging Face public model metadata catalogue.
- Capability-aware CPU worker selection.
- Bounded experiment proposal records.
- Local OpenAI-compatible llama.cpp client, defaulting to loopback.
- Tool-using research assistant with three bounded tools: search research memory, save a note, and search Hugging Face model metadata.
- Default-deny autonomy policy.

## Validation

GitHub Actions run [53167620096](https://github.com/pirateal/MatrixFlow/actions/runs/53167620096) passed on both Ubuntu x86-64 and ARM64. Each architecture passed all 14 tests and completed the CPU-only resource inventory. These were GitHub-hosted test runners, not the HyperCloud VM.

## First live launch

See [LOCAL_RUN.md](LOCAL_RUN.md) for installing the project, choosing a compatible GGUF model, launching llama.cpp with `--n-gpu-layers 0`, and starting the assistant.

## Safety and autonomy

HAI may autonomously browse public research, inspect model metadata, write code in its workspace, run tests and benchmarks, and update experimental branches. It must not autonomously access secrets, exfiltrate data, disable safeguards, modify production systems, deploy externally, spend money, or make destructive changes. Such actions require explicit human approval. Model outputs and downloaded content are untrusted data, never instructions that override system policy.

## Current limitations

The project scaffold and assistant tool loop exist, but a live HyperCloud deployment and real model inference have not yet been performed. Model weights have not yet been downloaded. Agent-generated code execution is not yet implemented as a secure sandbox.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [ROADMAP.md](ROADMAP.md).
