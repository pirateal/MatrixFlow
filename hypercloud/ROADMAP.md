# Implementation Roadmap

## H0 — Foundation (current)
- [x] Isolated development branch.
- [x] Project mission, architecture and autonomy boundaries.
- [ ] Resource inventory utility and tests.
- [ ] Durable research ledger and tests.
- [ ] Model metadata discovery and tests.
- [ ] CPU-only policy checks.

## H1 — First working research assistant
- Conversational interface backed by a small, qualified CPU model.
- Research planner with explicit task and resource budgets.
- Hugging Face model catalogue.
- Persistent conversation and research memory.
- Read-only research tools and sandboxed Python execution.
- Evaluation set for factuality, tool correctness and reproducibility.

## H2 — Model Observatory
- Model discovery across language, vision, audio, embedding, graph, time-series and 3D tasks.
- License and model-card review.
- Download manager with revision pinning, checksums and resumability.
- CPU smoke tests on x86-64 and ARM64.
- Performance/quality leaderboard.

## H3 — Distributed research fabric
- Authenticated worker registration and heartbeat.
- Capability-aware task scheduling.
- Durable task queue, retries and result provenance.
- Artifact cache and content-addressed storage.
- Worker loss and controller recovery tests.

## H4 — Research intelligence
- Literature ingestion with citations and source provenance.
- Hypothesis generation and experiment design.
- Independent critic/evaluator agent.
- Knowledge retrieval and contradiction tracking.
- Multi-model collaboration based on measured specialist performance.

## H5 — Controlled self-improvement
- Baseline capability suite.
- Isolated code-change proposals.
- Automated tests, security checks and performance comparisons.
- Regression detection and rollback.
- Human approval for protected-branch integration and production changes.

## Acceptance criteria for the first assistant

The first assistant is considered working only when it can:
1. answer a user query through a local CPU model;
2. call at least one bounded research tool;
3. cite retrieved sources or clearly state uncertainty;
4. persist and retrieve a research note across restart;
5. run a sandboxed experiment with resource limits;
6. record the experiment and its outcome;
7. pass automated tests on the controller platform.
