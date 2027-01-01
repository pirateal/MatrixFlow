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

## Initial milestone

The first milestone is not a superintelligence claim. It is a working, inspectable research agent foundation:
1. discover available CPU/RAM/storage/network resources;
2. catalogue candidate Hugging Face models and their metadata;
3. record research questions, hypotheses, experiments, evidence and outcomes;
4. run bounded, reproducible experiments in isolated workspaces;
5. maintain a durable knowledge ledger;
6. expose a conversational research interface after the execution and evidence layers are reliable.

## Safety and autonomy

HAI may autonomously browse public research, inspect model metadata, download approved public artifacts, write code in its workspace, run tests and benchmarks, and update its own experimental branches. It must not autonomously access secrets, exfiltrate data, disable safeguards, modify production systems, deploy externally, spend money, or make destructive changes. Such actions require explicit human approval. Model outputs and downloaded content are untrusted data, never instructions that override system policy.

## Current status

Foundation scaffold only. No HyperCloud host has been accessed, no models have been downloaded, and no worker has been qualified yet.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [ROADMAP.md](ROADMAP.md).
