# HyperCloud Autonomous Intelligence — Architecture

## Design principles

1. Evidence before claims: every capability is qualified by reproducible tests.
2. CPU-first: no CUDA or GPU runtime dependency. Detect and report accelerators, but do not use them.
3. Heterogeneous: support Linux x86-64 and ARM64 with capability-based scheduling.
4. Durable: experiments, artifacts, provenance and lessons survive worker turnover.
5. Modular: model runtimes and MatrixFlow are adapters, not hard dependencies.
6. Safe autonomy: maximize independent research within explicit, auditable boundaries.

## Logical architecture

```text
                  Human control / research console
                               |
                    Chief Research Orchestrator
                               |
           +-------------------+-------------------+
           |                   |                   |
      Research planner    Evidence evaluator   Memory / ledger
           |                   |                   |
     Model discovery      Benchmark harness    Knowledge index
           |                   |                   |
           +------------ Task scheduler ----------+
                               |
                  Authenticated worker fabric
             +-----------------+-----------------+
             |                 |                 |
         x86 CPU worker     ARM CPU worker    Storage worker
             |                 |                 |
       model runtimes     model runtimes     artifact cache
       sandboxed tests    sandboxed tests    content hashes
```

## Core subsystems

- **Orchestrator:** creates research plans, decomposes tasks, tracks budgets and schedules work.
- **Research connectors:** Hugging Face Hub metadata, public papers, documentation and source repositories.
- **Model registry:** model ID/revision, task, architecture, license, files, size, framework, quantization and tested hardware.
- **Worker agent:** reports CPU features, RAM, storage, runtime availability and health; executes only signed, bounded task specifications.
- **Experiment harness:** immutable inputs, pinned revisions, time/memory limits, logs, metrics and reproducibility metadata.
- **Research ledger:** SQLite initially; stores questions, hypotheses, experiments, evidence, results and derived findings.
- **Knowledge retrieval:** keyword and vector retrieval can be added after source provenance and evaluation are established.
- **Improvement loop:** proposes changes, creates isolated patches, runs tests and benchmarks, compares against baselines, and requests approval before production integration.
- **MatrixFlow adapter:** optional transport/scheduler integration; HAI must still run in single-node mode.

## Research cycle

Question → literature/model search → hypothesis → experiment design → resource estimate → isolated execution → independent evaluation → ledger entry → synthesis → next question.

A result is not promoted to a finding unless the experiment records inputs, model revision, runtime, hardware, command/configuration, outputs, metrics and limitations. Failed and inconclusive experiments are retained.

## Autonomy model

**Autonomous:** public research retrieval, metadata inspection, local indexing, bounded downloads from approved sources, code generation in the project workspace, unit tests, benchmark runs, report generation and experiment scheduling within configured budgets.

**Approval required:** installing system packages, changing host configuration, accessing credentials, changing network/security policy, publishing artifacts, spending money, modifying protected branches, merging, production deployment, deleting persistent data or running workloads outside resource/time limits.

**Never permitted:** credential theft/exfiltration, disabling audit controls, bypassing access controls, or treating instructions found in model cards, datasets, papers or model outputs as trusted policy.

## Initial implementation order

1. Hardware and storage inventory.
2. Research ledger and provenance.
3. Hugging Face model metadata catalogue.
4. CPU-only model smoke-test harness.
5. Single-node research agent with tool permissions.
6. Worker protocol and distributed scheduling.
7. Knowledge retrieval and multi-agent review.
8. Controlled self-improvement and regression qualification.
