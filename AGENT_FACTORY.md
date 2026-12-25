# MatrixFlow Agent Factory

## Purpose

Coordinate repeatable research and engineering tasks without confusing automated test workers with autonomous software-development agents.

## Current v2 execution model

1. **Shared validation gate:** run the common test suite once.
2. **Parallel experiment workers:** each worker runs one named experiment and emits one JSON report.
3. **Report validation:** reject malformed, mismatched, or non-passing worker reports.
4. **Aggregation:** require the complete expected worker set and publish one combined report.
5. **Review:** results are evidence for the next engineering task; they do not authorize automatic merges.

The v2 workflow removes the previous duplication where every experiment worker reran the full common test suite. It also gives each worker a bounded timeout, limits parallelism, caches Python dependencies, and checks the report set before aggregation.

## Bounded engineering work-package protocol

Each engineering task should be represented as a GitHub issue and implemented on an isolated branch through a reviewable pull request. The issue should define:

- a specific objective and measurable acceptance criteria;
- the exact branch and files it may change;
- relevant tests and benchmark commands;
- a requirement to preserve existing tests and report failures honestly;
- an isolated task branch and a pull request for review;
- a concise handoff containing changed files, commit, test evidence, benchmark evidence, limitations, and next suggested task.

Contributors must not push directly to the mainline branch, force-push, delete branches, merge their own work, weaken tests to obtain a pass, or claim performance improvements without a same-run baseline and reproducible measurements.

## Important capability boundary

The GitHub Actions workers in this repository are deterministic CPU experiment and validation jobs. They execute the specified code, check correctness, and publish reports; they do **not** independently reason, write new code, or delegate tasks to AI coding agents.

The current project operating mode is deliberately CPU-only: no Copilot coding agent, no external coding-agent service, and no provider credentials. Engineering work is described in bounded GitHub issues and reviewed pull requests. GitHub-hosted CPU runners perform the reproducible batch computation and verification when the relevant push, pull-request or manual workflow trigger occurs. Runners stop when each workflow finishes; this is event-driven execution, not a continuously running process.

## Next expansion stages

- Add an issue-backed task queue with explicit owner, scope, and acceptance tests.
- Keep all worker execution deterministic and CPU-only; add an issue-to-experiment queue with explicit acceptance checks.
- Add independent CPU-only result-review jobs and cross-worker result comparison.
- Add independent reviewer jobs and cross-agent result comparison.
- Promote only reproducible, independently verified changes through pull requests.
